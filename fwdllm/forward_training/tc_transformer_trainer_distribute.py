# coding: utf-8

from __future__ import absolute_import, division, print_function

import copy
from hashlib import shake_128
import logging

import numpy as np
import sklearn
import torch
from torch import nn
from training.utils.text_classification_utils import *
from forward_training.utils.fwdgrad_utils import *
from torch.nn import CrossEntropyLoss
from transformers import (
    AdamW,
    get_linear_schedule_with_warmup,
)
from functools import partial
import functorch as fc
from torch.cuda.amp import autocast


class ForwardTextClassificationTrainer:
    def __init__(self, args, device, model, train_dl=None, test_dl=None):
        self.args = args
        self.device = device

        # set data
        self.num_labels = args.num_labels
        self.set_data(train_dl, test_dl)

        # model
        self.model = model
        if self.args.model_type == "distilbert":
            self.model.add_module('pre_classifier',nn.Sequential())
        self.model.to(self.device)

        # training results
        self.results = {}
        self.best_accuracy = 0.0

        # freeze
        self.freeze_layers = args.freeze_layers.split(",") if args.freeze_layers else []

        self.grad_zoo = None
        self.pert = None

        self.update = False

    
    def get_model_params(self):
        return self.model.cpu().state_dict()
    
    def get_model(self):
        return self.model

    def set_model_params(self, model_parameters):
        self.model.load_state_dict(model_parameters)

    def set_data(self, train_dl=None, test_dl=None):
        # Used for fedtrainer
        self.train_dl = train_dl
        self.test_dl = test_dl
    
    def set_perturbation(self, perturbation):
        # 保证所有张量都在 GPU
        self.pert = [p.to(self.device, non_blocking=True) for p in perturbation]
        logging.info("Set perturbation in client.")

    def train_model(self, device=None, args=None):
        if not device:
            device = self.device

        logging.info("train_model self.device: " + str(device))
        self.model.to(device)

        parameter_number = get_parameter_number(self.model)
        logging.info(get_parameter_number(self.model))

        trainable_params_number = parameter_number['Trainable']
        logging.info("trainable_params_number: " + str(trainable_params_number))
        self.fmodel, self.params, self.buffers = fc.make_functional_with_buffers(self.model)

        # training result
        global_step = 0
        tr_loss, logging_loss = 0.0, 0.0

        # 批次内扰动数量
        v_num = args.v_num if args is not None else self.args.v_num
        logging.info("v_num: " + str(v_num))
        logging.info("data_id: " + str(args.data_id))
        if args.data_id == 0:
            self.grad_zoo = [torch.zeros_like(p) for p in self.params]

        coeff_pert_p = None
        coeff_pert_v = None
        coeff_v_only = None
        if (self.pert is not None) and (args.round_idx != 0):
            coeff_pert_p = args.beta * math.sqrt((1 - args.alpha) / args.pool_size)
            coeff_pert_v = args.beta * math.sqrt(args.alpha)#trainable_params_number
        else:
            coeff_v_only = args.beta * math.sqrt(1.0)#trainable_params_number


        with torch.no_grad():
            logging.info("Start training with Forward Gradient. epoch=" + str(self.args.epochs))
            
            for epoch in range(0, self.args.epochs):
                # logging.info(f"train_dl is None: {self.train_dl is None}, len: {len(self.train_dl) if self.train_dl is not None else 'None'}")
                for batch_idx, batch in enumerate(self.train_dl):
                    # logging.info("batch_idx:" + str(batch_idx))

                    batch = tuple(t for t in batch)
                    x = batch[1].to(device)
                    labels = batch[4].to(device)

                    # 优化函数
                    f = partial(
                        functional_get_loss,
                        model=self.fmodel,
                        buffers = self.buffers,
                        num_classes = self.num_labels,
                        x=x,
                        t=labels,
                    )

                    grad_zoo_accum = [torch.zeros_like(p, device=device) for p in self.params]

                    for v_idx in range(v_num):
                        v_params = [torch.randn_like(p, device=device) if p.requires_grad == True else torch.zeros_like(p, device=device) 
                                    for p in self.params]
                        
                        # === 采样 100 个非零值 ===
                        # flat_v = torch.cat([v.flatten() for v in v_params])
                        # flat_nonzero = flat_v[flat_v != 0].abs()          # 过滤 0
                        # sample_cnt = min(100, flat_nonzero.numel())
                        # sample_vals = flat_nonzero[torch.randperm(flat_nonzero.numel())[:sample_cnt]]
                        # mean_val = sample_vals.mean().item() if sample_cnt > 0 else 0.0

                        # #logging.info(f"[Client] v_params NONZERO sample(100): {sample_vals.cpu().tolist()}")
                        # logging.info(f"[Client] v_params NONZERO mean(100):  {mean_val:.6f}")

                        # print("DEBUG: v_params=" + str(v_params), flush=True)
                                        
                        # logging.info("self.pert is not None: " + str(self.pert is not None))

                        if (self.pert is not None) and (args.round_idx != 0):
                            final_perturbation = [
                                coeff_pert_p * p + coeff_pert_v * v
                                for p, v in zip(self.pert, v_params)
                            ]
                        else:
                            final_perturbation = [coeff_v_only * v for v in v_params]
                        # if args.round_idx == 2:
                        #     print("DEBUG: self.pert=" + str(self.pert), flush=True)
                        #     print("DEBUG: final_perturbation=" + str(final_perturbation), flush=True)

                                                # === 采样 100 个非零值 ===
                        # flat_v = torch.cat([v.flatten() for v in final_perturbation])
                        # flat_nonzero = flat_v[flat_v != 0].abs()          # 过滤 0
                        # sample_cnt = min(100, flat_nonzero.numel())
                        # sample_vals = flat_nonzero[torch.randperm(flat_nonzero.numel())[:sample_cnt]]
                        # mean_val = sample_vals.mean().item() if sample_cnt > 0 else 0.0
                        # logging.info(f"[Client1] final NONZERO mean(100):  {mean_val:.6f}")
                        # logging.info(str(final_perturbation))

                        # 计算方向导数
                        loss, jvp = calculate_jvp(f, self.params, final_perturbation)
                        #logging.info(f"[Client] jvp={jvp.item():.4f}, loss={loss.item():.4f}")
                        
                        # logging.info("jvp=" + str(jvp))
                        
                        # 计算梯度
                        for j, fg in enumerate(grad_zoo_accum):
                            fg.add_(jvp * final_perturbation[j])

                    for j in range(len(self.grad_zoo)):
                        self.grad_zoo[j] += grad_zoo_accum[j] / v_num #此处修改测试


                    current_loss = loss.item()
                    logging.info("epoch = %d, batch_idx = %d/%d, loss = %s" % (epoch, batch_idx,
                                                                            len(self.train_dl), current_loss))

                    global_step += 1
                    if self.args.evaluate_during_training and (self.args.evaluate_during_training_steps > 0
                                                                and global_step!=0  and global_step % self.args.evaluate_during_training_steps == 0):
                        results, _, _ = self.eval_model(epoch, global_step)

                    if self.args.is_debug_mode == 1 and global_step > 3:
                        break

        logging.info("ZOO training finished")
        return global_step, tr_loss / global_step


    def train_model_bp(self, device=None):
        if not device:
            device = self.device

        logging.info("train_model self.device: " + str(device))
        self.model.to(device)

        logging.info(get_parameter_number(self.model))
        self.fmodel, self.params, self.buffers = fc.make_functional_with_buffers(self.model)

        trainable_mask = [p.requires_grad for p in self.params]

        # training result
        global_step = 0
        tr_loss, logging_loss = 0.0, 0.0

        self.grad_bp = [torch.zeros_like(p) for p in self.params]

    
        for epoch in range(0, self.args.epochs):
            for batch_idx, batch in enumerate(self.train_dl):
                batch = tuple(t for t in batch)
                x = batch[1].to(device)
                labels = batch[4].to(device)

                f = partial(
                    functional_get_loss,
                    model=self.fmodel,
                    buffers=self.buffers,
                    num_classes=self.num_labels,
                    x=x,
                    t=labels,
                )

                loss = f(self.params)

                current_loss = loss.item()
                logging.info("Training with BP in the cloud: epoch = %d, batch_idx = %d/%d, loss = %s" % (epoch, batch_idx,
                                                                           len(self.train_dl), current_loss))

                if self.args.gradient_accumulation_steps > 1:
                    loss = loss / self.args.gradient_accumulation_steps

                grads = torch.autograd.grad(
                    loss,
                    [p for p, flag in zip(self.params, trainable_mask) if flag],
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )

                gi = 0
                for i, flag in enumerate(trainable_mask):
                    if flag:
                        g = grads[gi]
                        gi += 1
                        if g is not None:
                            self.grad_bp[i] += g.detach()
                        else:
                            logging.warning(f"Param {i} has no gradient in this batch.")

                global_step += 1
                if self.args.is_debug_mode == 1 and global_step > 3:
                    break

            num_batches = len(self.train_dl)
            for i in range(len(self.grad_bp)):
                self.grad_bp[i] /= num_batches

        logging.info("BP training finished")
        return global_step, tr_loss

    
    
    ## 增加 BP 训练
    # def train_model_bp(self, device=None):
    #     if not device:
    #         device = self.device

    #     logging.info("train_model self.device: " + str(device))
    #     self.model.to(device)

    #     logging.info(get_parameter_number(self.model))
    #     self.fmodel, self.params, self.buffers = fc.make_functional_with_buffers(self.model)

    #     # training result
    #     global_step = 0
    #     tr_loss, logging_loss = 0.0, 0.0

    #     # if self.args.fl_algorithm == "FedProx":
    #     #     global_model = copy.deepcopy(self.model)

    #     self.grad_bp = [torch.zeros_like(p) for p in self.params]

    #     for epoch in range(0, self.args.epochs):

    #         for batch_idx, batch in enumerate(self.train_dl):
    #             self.model.train()
    #             batch = tuple(t for t in batch)
    #             # dataset = TensorDataset(all_guid, all_input_ids, all_input_mask, all_segment_ids, all_label_ids)
    #             x = batch[1].to(device)
    #             labels = batch[4].to(device)

    #             output = self.model(x)
                
    #             logits = output[0]

    #             loss_fct = CrossEntropyLoss()
    #             loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                

    #             # if self.args.fl_algorithm == "FedProx":
    #             #     fed_prox_reg = 0.0
    #             #     mu = self.args.fedprox_mu
    #             #     for (p, g_p) in zip(self.model.parameters(),
    #             #                         global_model.parameters()):
    #             #         fed_prox_reg += ((mu / 2) * torch.norm((p - g_p.data)) ** 2)
    #             #     loss += fed_prox_reg

    #             current_loss = loss.item()
    #             logging.info("Training with BP in the cloud: epoch = %d, batch_idx = %d/%d, loss = %s" % (epoch, batch_idx,
    #                                                                        len(self.train_dl), current_loss))

    #             if self.args.gradient_accumulation_steps > 1:
    #                 loss = loss / self.args.gradient_accumulation_steps

    #             loss.backward()
    #             for i,p in enumerate(self.model.parameters()):
    #                 if p.grad is not None:
    #                     self.grad_bp[i] += p.grad.data
    #             self.model.zero_grad()

    #             if self.args.is_debug_mode == 1 and global_step > 3:
    #                 break
        
    #         num_batches = len(self.train_dl)
    #         for i in range(len(self.grad_bp)):
    #             self.grad_bp[i] /= num_batches

    #     logging.info("BP training finished")

    #     return global_step, tr_loss
        
    
    
    def eval_model(self, device=None):
        if not device:
            device = self.device

        results = {}

        eval_loss = 0.0
        nb_eval_steps = 0
        n_batches = len(self.test_dl)
        test_sample_len = len(self.test_dl.dataset)
        preds = np.empty((test_sample_len, self.num_labels))

        out_label_ids = np.empty(test_sample_len)
        self.model.to(device)
        self.model.eval()
        self.fmodel, self.params, self.buffers = fc.make_functional_with_buffers(self.model)
        logging.info("len(test_dl) = %d, n_batches = %d" % (len(self.test_dl), n_batches))
        for i, batch in enumerate(self.test_dl):
            with torch.no_grad():
                batch = tuple(t.to(device) for t in batch)
                x = batch[1]
                labels = batch[4]

                output = self.model(x)
                logits = output[0]

                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                eval_loss += loss.item()

            nb_eval_steps += 1
            start_index = self.args.eval_batch_size * i

            end_index = start_index + self.args.eval_batch_size if i != (n_batches - 1) else test_sample_len
            preds[start_index:end_index] = logits.detach().cpu().numpy()
            out_label_ids[start_index:end_index] = labels.detach().cpu().numpy()

        eval_loss = eval_loss / nb_eval_steps

        model_outputs = preds
        preds = np.argmax(preds, axis=1)
        result, wrong = self.compute_metrics(preds, out_label_ids, self.test_dl.examples)
        result["eval_loss"] = eval_loss
        results.update(result)

        self.results.update(result)
        logging.info(self.results)

        return result, model_outputs, wrong
    
    def compute_metrics(self, preds, labels, eval_examples=None):
        assert len(preds) == len(labels)

        extra_metrics = {}
        extra_metrics["acc"] = sklearn.metrics.accuracy_score(labels, preds)
        mismatched = labels != preds

        if eval_examples:
            wrong = [i for (i, v) in zip(eval_examples, mismatched) if v.any()]
        else:
            wrong = ["NA"]

        mcc = matthews_corrcoef(labels, preds)

        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        return (
            {**{"mcc": mcc, "tp": tp, "tn": tn, "fp": fp, "fn": fn}, **extra_metrics},
            wrong,
        )

def get_parameter_number(net):
    total_num = sum(p.numel() for p in net.parameters())
    trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}
