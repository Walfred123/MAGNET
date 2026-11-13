# coding: utf-8

r"""
################################
"""

import os
import itertools
import json
import torch
import torch.optim as optim
from torch.nn.utils.clip_grad import clip_grad_norm_
import numpy as np
import matplotlib.pyplot as plt

from time import time
from logging import getLogger

from utils.utils import get_local_time, early_stopping, dict2str
from utils.topk_evaluator import TopKEvaluator


class AbstractTrainer(object):
    r"""Trainer Class is used to manage the training and evaluation processes of recommender system models.
    AbstractTrainer is an abstract class in which the fit() and evaluate() method should be implemented according
    to different training and evaluation strategies.
    """

    def __init__(self, config, model):
        self.config = config
        self.model = model

    def fit(self, train_data):
        r"""Train the model based on the train data.

        """
        raise NotImplementedError('Method [next] should be implemented.')

    def evaluate(self, eval_data):
        r"""Evaluate the model based on the eval data.

        """

        raise NotImplementedError('Method [next] should be implemented.')


class Trainer(AbstractTrainer):
    r"""The basic Trainer for basic training and evaluation strategies in recommender systems. This class defines common
    functions for training and evaluation processes of most recommender system models, including fit(), evaluate(),
   and some other features helpful for model training and evaluation.

    Generally speaking, this class can serve most recommender system models, If the training process of the model is to
    simply optimize a single loss without involving any complex training strategies, such as adversarial learning,
    pre-training and so on.

    Initializing the Trainer needs two parameters: `config` and `model`. `config` records the parameters information
    for controlling training and evaluation, such as `learning_rate`, `epochs`, `eval_step` and so on.
    `model` is the instantiated object of a recommender model class.

    """

    def __init__(self, config, model):
        super(Trainer, self).__init__(config, model)

        self.logger = getLogger()
        self.learner = config['learner']
        self.learning_rate = config['learning_rate']
        self.epochs = config['epochs']
        self.eval_step = min(config['eval_step'], self.epochs)
        self.stopping_step = config['stopping_step']
        self.clip_grad_norm = config['clip_grad_norm']
        self.valid_metric = config['valid_metric'].lower()
        self.valid_metric_bigger = config['valid_metric_bigger']
        self.test_batch_size = config['eval_batch_size']
        self.device = config['device']
        self.weight_decay = 0.0
        if config['weight_decay'] is not None:
            wd = config['weight_decay']
            self.weight_decay = eval(wd) if isinstance(wd, str) else wd

        if getattr(model, 'explicit_l2_regularization', False):
            # MAGNET includes lambda * ||Theta||^2 in calculate_loss.
            self.weight_decay = 0.0
        self.req_training = config['req_training']

        self.start_epoch = 0
        self.cur_step = 0

        tmp_dd = {}
        for j, k in list(itertools.product(config['metrics'], config['topk'])):
            tmp_dd[f'{j.lower()}@{k}'] = 0.0
        self.best_valid_score = -1
        self.best_valid_result = tmp_dd
        self.best_test_upon_valid = tmp_dd
        self.train_loss_dict = dict()
        self.optimizer = self._build_optimizer()
        self.stage2_global_lr_scale = float(
            config['stage2_global_lr_scale']
            if config['stage2_global_lr_scale'] is not None else 1.0)
        if not 0.0 < self.stage2_global_lr_scale <= 1.0:
            raise ValueError('stage2_global_lr_scale must be in (0, 1]')
        self._stage2_lr_scaled = False

        #fac = lambda epoch: 0.96 ** (epoch / 50)
        lr_scheduler = config['learning_rate_scheduler']        # check zero?
        fac = lambda epoch: lr_scheduler[0] ** (epoch / lr_scheduler[1])
        scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=fac)
        self.lr_scheduler = scheduler

        self.eval_type = config['eval_type']
        self.evaluator = TopKEvaluator(config)

        self.item_tensor = None
        self.tot_item_num = None

    def _build_optimizer(self):
        r"""Init the Optimizer

        Returns:
            torch.optim: the optimizer
        """
        if self.learner.lower() == 'adam':
            optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'sgd':
            optimizer = optim.SGD(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'adagrad':
            optimizer = optim.Adagrad(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'rmsprop':
            optimizer = optim.RMSprop(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        else:
            self.logger.warning('Received unrecognized optimizer, set default Adam optimizer')
            optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        return optimizer

    def _train_epoch(self, train_data, epoch_idx, loss_func=None):
        r"""Train the model in an epoch

        Args:
            train_data (DataLoader): The train data.
            epoch_idx (int): The current epoch id.
            loss_func (function): The loss function of :attr:`model`. If it is ``None``, the loss function will be
                :attr:`self.model.calculate_loss`. Defaults to ``None``.

        Returns:
            float/tuple: The sum of loss returned by all batches in this epoch. If the loss in each batch contains
            multiple parts and the model return these multiple parts loss instead of the sum of loss, It will return a
            tuple which includes the sum of loss in each part.
        """
        if not self.req_training:
            return 0.0, []
        self.model.train()
        loss_func = loss_func or self.model.calculate_loss
        total_loss = None
        loss_batches = []
        for batch_idx, interaction in enumerate(train_data):
            self.optimizer.zero_grad()
            losses = loss_func(interaction)
            if isinstance(losses, tuple):
                loss = sum(losses)
                loss_tuple = tuple(per_loss.item() for per_loss in losses)
                total_loss = loss_tuple if total_loss is None else tuple(map(sum, zip(total_loss, loss_tuple)))
            else:
                loss = losses
                total_loss = losses.item() if total_loss is None else total_loss + losses.item()
            if self._check_nan(loss):
                self.logger.info('Loss is nan at epoch: {}, batch index: {}. Exiting.'.format(epoch_idx, batch_idx))
                return loss, torch.tensor(0.0)
            loss.backward()
            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), **self.clip_grad_norm)
            self.optimizer.step()
            if hasattr(self.model, 'post_optimization_step'):
                self.model.post_optimization_step()
            loss_batches.append(loss.detach())
            # for test
            #if batch_idx == 0:
            #    break
        return total_loss, loss_batches

    def _valid_epoch(self, valid_data):
        r"""Valid the model with valid data

        Args:
            valid_data (DataLoader): the valid data

        Returns:
            float: valid score
            dict: valid result
        """
        valid_result = self.evaluate(valid_data)
        valid_score = valid_result[self.valid_metric] if self.valid_metric else valid_result['NDCG@20']
        return valid_score, valid_result

    def _check_nan(self, loss):
        if torch.isnan(loss):
            #raise ValueError('Training loss is nan')
            return True

    def _generate_train_loss_output(self, epoch_idx, s_time, e_time, losses):
        train_loss_output = 'epoch %d training [time: %.2fs, ' % (epoch_idx, e_time - s_time)
        if isinstance(losses, tuple):
            train_loss_output = ', '.join('train_loss%d: %.4f' % (idx + 1, loss) for idx, loss in enumerate(losses))
        else:
            train_loss_output += 'train loss: %.4f' % losses
        return train_loss_output + ']'

    def fit(self, train_data, valid_data=None, test_data=None, saved=False, verbose=True):
        r"""Train the model based on the train data and the valid data.

        Args:
            train_data (DataLoader): the train data
            valid_data (DataLoader, optional): the valid data, default: None.
                                               If it's None, the early_stopping is invalid.
            test_data (DataLoader, optional): None
            verbose (bool, optional): whether to write training and evaluation information to logger, default: True
            saved (bool, optional): whether to save the model parameters, default: True

        Returns:
             (float, dict): best valid score and best valid result. If valid_data is None, it returns (-1, None)
        """
        for epoch_idx in range(self.start_epoch, self.epochs):
            # train
            training_start_time = time()
            self.model.pre_epoch_processing()
            train_loss, _ = self._train_epoch(train_data, epoch_idx)
            if torch.is_tensor(train_loss):
                # get nan loss
                break
            #for param_group in self.optimizer.param_groups:
            #    print('======lr: ', param_group['lr'])
            self.lr_scheduler.step()

            self.train_loss_dict[epoch_idx] = sum(train_loss) if isinstance(train_loss, tuple) else train_loss
            training_end_time = time()
            train_loss_output = \
                self._generate_train_loss_output(epoch_idx, training_start_time, training_end_time, train_loss)
            post_info = self.model.post_epoch_processing()
            if (not self._stage2_lr_scaled and
                    self.stage2_global_lr_scale < 1.0 and
                    hasattr(self.model, 'routing_stage') and
                    int(self.model.routing_stage.item()) == 2):
                for group in self.optimizer.param_groups:
                    group['lr'] *= self.stage2_global_lr_scale
                self.lr_scheduler.base_lrs = [
                    lr * self.stage2_global_lr_scale
                    for lr in self.lr_scheduler.base_lrs
                ]
                self._stage2_lr_scaled = True
                self.logger.info(
                    'MAGNET_STAGE2_LR_SCALE %.6f current_lr %.8g',
                    self.stage2_global_lr_scale,
                    self.optimizer.param_groups[0]['lr'])
            if verbose:
                self.logger.info(train_loss_output)
                if post_info is not None:
                    self.logger.info(post_info)

            # eval: To ensure the test result is the best model under validation data, set self.eval_step == 1
            if (epoch_idx + 1) % self.eval_step == 0:
                valid_start_time = time()
                valid_score, valid_result = self._valid_epoch(valid_data)
                self.best_valid_score, self.cur_step, stop_flag, update_flag = early_stopping(
                    valid_score, self.best_valid_score, self.cur_step,
                    max_step=self.stopping_step, bigger=self.valid_metric_bigger)
                valid_end_time = time()
                valid_score_output = "epoch %d evaluating [time: %.2fs, valid_score: %f]" % \
                                     (epoch_idx, valid_end_time - valid_start_time, valid_score)
                valid_result_output = 'valid result: \n' + dict2str(valid_result)
                # test
                _, test_result = self._valid_epoch(test_data)
                if verbose:
                    self.logger.info(valid_score_output)
                    self.logger.info(valid_result_output)
                    self.logger.info('test result: \n' + dict2str(test_result))
                if update_flag:
                    update_output = '██ ' + self.config['model'] + '--Best validation results updated!!!'
                    if verbose:
                        self.logger.info(update_output)
                    self.best_valid_result = valid_result
                    self.best_test_upon_valid = test_result
                    #self.model.save_best()

                if stop_flag:
                    stop_output = '+++++Finished training, best eval result in epoch %d' % \
                                  (epoch_idx - self.cur_step * self.eval_step)
                    if verbose:
                        self.logger.info(stop_output)
                    break
        return self.best_valid_score, self.best_valid_result, self.best_test_upon_valid


    @torch.no_grad()
    def evaluate(self, eval_data, is_test=False, idx=0):
        r"""Evaluate the model based on the eval data.
        Returns:
            dict: eval result, key is the eval metric and value in the corresponding metric value
        """
        self.model.eval()

        # batch full users
        batch_matrix_list = []
        embedding = self.model.pre_epoch_processing
        for batch_idx, batched_data in enumerate(eval_data):
            # predict: interaction without item ids
            scores = self.model.full_sort_predict(batched_data)
            masked_items = batched_data[1]
            # mask out pos items
            scores[masked_items[0], masked_items[1]] = -1e10
            # rank and get top-k
            _, topk_index = torch.topk(scores, max(self.config['topk']), dim=-1)  # nusers x topk
            batch_matrix_list.append(topk_index)
        return self.evaluator.evaluate(batch_matrix_list, eval_data, is_test=is_test, idx=idx)

    def plot_train_loss(self, show=True, save_path=None):
        r"""Plot the train loss in each epoch

        Args:
            show (bool, optional): whether to show this figure, default: True
            save_path (str, optional): the data path to save the figure, default: None.
                                       If it's None, it will not be saved.
        """
        epochs = list(self.train_loss_dict.keys())
        epochs.sort()
        values = [float(self.train_loss_dict[epoch]) for epoch in epochs]
        plt.plot(epochs, values)
        plt.xticks(epochs)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        if show:
            plt.show()
        if save_path:
            plt.savefig(save_path)


class MagnetTrainer(Trainer):
    """Validation-selected trainer with paper-grade timing and checkpoints."""

    def __init__(self, config, model):
        super().__init__(config, model)
        self.run_dir = os.path.abspath(str(config['run_dir']))
        self.evaluate_test_once = str(config['evaluate_test']).lower() in {
            '1', 'true', 'yes', 'y'
        }
        os.makedirs(self.run_dir, exist_ok=True)
        self.best_path = os.path.join(self.run_dir, 'best.pt')
        self.latest_path = os.path.join(self.run_dir, 'latest.pt')
        self.history = []
        self.epoch_trace = []
        self.profile_warmup_epochs = int(config['profile_warmup_epochs'] or 0)
        self.routing_trace_path = os.path.join(self.run_dir, 'routing_updates.jsonl')
        with open(self.routing_trace_path, 'w'):
            pass
        self.timing = {
            'train_seconds': 0.0, 'validation_seconds': 0.0,
            'test_seconds': 0.0, 'checkpoint_seconds': 0.0,
            'epoch_train_seconds': [], 'validation_events': [],
        }
        self._json_dump(os.path.join(self.run_dir, 'resolved_config.json'),
                        dict(config.final_config_dict))

    @staticmethod
    def _json_dump(path, payload):
        temp_path = path + '.tmp'
        with open(temp_path, 'w') as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        os.replace(temp_path, path)

    def _checkpoint_payload(self, epoch):
        return {
            'epoch': epoch, 'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.lr_scheduler.state_dict(),
            'best_valid_score': self.best_valid_score,
            'best_valid_result': self.best_valid_result,
            'config_id': self.config['config_id'],
        }

    def _save_checkpoint(self, path, epoch):
        start = time()
        temp_path = path + '.tmp'
        torch.save(self._checkpoint_payload(epoch), temp_path)
        os.replace(temp_path, path)
        self.timing['checkpoint_seconds'] += time() - start

    def fit(self, train_data, valid_data=None, test_data=None, saved=True, verbose=True):
        wall_start = time()
        cuda_training = self.device.type == 'cuda'
        peak_training_bytes = 0
        best_epoch = -1

        for epoch_idx in range(self.start_epoch, self.epochs):
            if cuda_training:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            train_start = time()
            self.model.pre_epoch_processing()
            train_loss, _ = self._train_epoch(train_data, epoch_idx)
            if torch.is_tensor(train_loss):
                raise RuntimeError('NaN training loss at epoch {}'.format(epoch_idx))
            self.lr_scheduler.step()
            if cuda_training:
                torch.cuda.synchronize(self.device)
                peak_training_bytes = max(peak_training_bytes, int(torch.cuda.max_memory_allocated(self.device)))
            train_seconds = time() - train_start
            self.timing['train_seconds'] += train_seconds
            self.timing['epoch_train_seconds'].append(train_seconds)
            self.model.post_epoch_processing()
            if (not self._stage2_lr_scaled and
                    self.stage2_global_lr_scale < 1.0 and
                    hasattr(self.model, 'routing_stage') and
                    int(self.model.routing_stage.item()) == 2):
                lr_before = self.optimizer.param_groups[0]['lr']
                for group in self.optimizer.param_groups:
                    group['lr'] *= self.stage2_global_lr_scale
                self.lr_scheduler.base_lrs = [
                    lr * self.stage2_global_lr_scale
                    for lr in self.lr_scheduler.base_lrs
                ]
                self._stage2_lr_scaled = True
                self.logger.info(
                    'MAGNET_STAGE2_LR_SCALE %.6f lr_before %.8g lr_after %.8g',
                    self.stage2_global_lr_scale,
                    lr_before,
                    self.optimizer.param_groups[0]['lr'])
            epoch_diag = self.model.epoch_diagnostics()
            with open(self.routing_trace_path, 'a') as trace:
                for row in self.model._update_trace:
                    trace.write(json.dumps(row, sort_keys=True) + '\n')
            self.epoch_trace.append({
                'epoch': epoch_idx,
                'train_loss': train_loss,
                'train_seconds': train_seconds,
                'diagnostics': epoch_diag,
            })
            self._json_dump(os.path.join(self.run_dir, 'epoch_trace.json'), self.epoch_trace)
            if verbose:
                self.logger.info(self._generate_train_loss_output(epoch_idx, train_start, time(), train_loss))
                self.logger.info('MAGNET_DIAGNOSTICS ' + json.dumps(epoch_diag, sort_keys=True))

            if (epoch_idx + 1) % self.eval_step != 0:
                continue
            valid_start = time()
            valid_score, valid_result = self._valid_epoch(valid_data)
            valid_seconds = time() - valid_start
            self.timing['validation_seconds'] += valid_seconds
            self.timing['validation_events'].append({
                'epoch': epoch_idx, 'seconds': valid_seconds,
                'score': valid_score, 'result': valid_result,
            })
            self.best_valid_score, self.cur_step, stop_flag, update_flag = early_stopping(
                valid_score, self.best_valid_score, self.cur_step,
                max_step=self.stopping_step, bigger=self.valid_metric_bigger)
            self.history.append({
                'epoch': epoch_idx, 'train_loss': train_loss,
                'train_seconds': train_seconds, 'valid_seconds': valid_seconds,
                'valid': valid_result, 'diagnostics': epoch_diag,
                'is_best': bool(update_flag),
            })
            if verbose:
                self.logger.info('epoch %d evaluating [time: %.2fs, valid_score: %f]' %
                                 (epoch_idx, valid_seconds, valid_score))
                self.logger.info('valid result: \n' + dict2str(valid_result))
            if update_flag:
                best_epoch = epoch_idx
                self.best_valid_result = valid_result
                self._save_checkpoint(self.best_path, epoch_idx)
                if verbose:
                    self.logger.info('██ MAGNET--Best validation results updated and saved')
            self._save_checkpoint(self.latest_path, epoch_idx)
            self._json_dump(os.path.join(self.run_dir, 'history.json'), self.history)
            if stop_flag:
                if verbose:
                    self.logger.info('+++++Finished training, best eval result in epoch %d' % best_epoch)
                break

        if best_epoch < 0 or not os.path.exists(self.best_path):
            raise RuntimeError('training ended without a valid checkpoint')
        final_epoch_diagnostics = self.model.epoch_diagnostics()
        self._json_dump(os.path.join(self.run_dir, 'routing_stages.json'), self.model.stage_diagnostics())
        from scripts.summarize_routing import summarize_updates
        self._json_dump(os.path.join(self.run_dir, 'routing_summary.json'), summarize_updates(self.routing_trace_path))
        checkpoint = torch.load(self.best_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model'])
        if self.evaluate_test_once:
            test_start = time()
            test_result = self.evaluate(test_data, is_test=True)
            self.timing['test_seconds'] = time() - test_start
        else:
            test_result = {}
            self.timing['test_seconds'] = 0.0
        self.best_test_upon_valid = test_result
        self.timing['wall_seconds'] = time() - wall_start
        self.timing['best_epoch'] = best_epoch
        self.timing['epochs_completed'] = len(self.timing['epoch_train_seconds'])
        self.timing['peak_gpu_memory_bytes'] = (
            peak_training_bytes)
        self.timing['mean_epoch_train_seconds_all'] = (
            self.timing['train_seconds'] / max(self.timing['epochs_completed'], 1))
        steady = self.timing['epoch_train_seconds'][self.profile_warmup_epochs:]
        self.timing['profile_warmup_epochs'] = self.profile_warmup_epochs
        self.timing['profiled_epochs'] = len(steady)
        self.timing['mean_epoch_train_seconds'] = sum(steady) / len(steady) if steady else None
        self.timing['memory_scope'] = 'training only; excludes validation and test'

        self.timing['mean_validation_seconds'] = (
            self.timing['validation_seconds'] / max(len(self.timing['validation_events']), 1))
        self._json_dump(os.path.join(self.run_dir, 'timing.json'), self.timing)
        self._json_dump(os.path.join(self.run_dir, 'learned_templates.json'), self.model.template_diagnostics())
        self._json_dump(os.path.join(self.run_dir, 'summary.json'), {
            'config_id': self.config['config_id'], 'best_epoch': best_epoch,
            'best_valid': self.best_valid_result, 'test': test_result,
            'timing': self.timing,
            'final_epoch_diagnostics': final_epoch_diagnostics,
            'selected_checkpoint_update': int(self.model.global_step.item()),
            'selected_checkpoint_stage': (2 if 0 < int(self.model.stage2_start_step.item()) <= int(self.model.global_step.item()) else 1),
            'selected_checkpoint_next_update_stage': int(self.model.routing_stage.item()),
        })
        if verbose and self.evaluate_test_once:
            self.logger.info('best checkpoint test result: \n' + dict2str(test_result))
        return self.best_valid_score, self.best_valid_result, self.best_test_upon_valid
