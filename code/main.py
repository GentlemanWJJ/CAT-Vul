from __future__ import absolute_import, division, print_function
import argparse
import logging
import os
import pickle
import random
import numpy as np
import torch
import json
from torch.utils.data import DataLoader, Dataset, SequentialSampler, RandomSampler
from transformers import ( get_linear_schedule_with_warmup, RobertaTokenizer, RobertaModel)
from torch.optim import AdamW

from tqdm import tqdm
from model import Model

import pandas as pd
# metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tree_sitter import Language, Parser
from parser import DFG_csharp
from sklearn.metrics import confusion_matrix
import os
from parser import (
    remove_comments_and_docstrings,
    tree_to_token_index,
    index_to_code_token,
    tree_to_variable_index,
)

dfg_function = {
    "c_sharp": DFG_csharp,
}

# load parsers
parsers = {}
for lang in dfg_function:
    LANGUAGE = Language("parser/my-languages.so", lang)
    parser = Parser()
    parser.set_language(LANGUAGE)
    parser = [parser, dfg_function[lang]]
    parsers[lang] = parser

cpu_cont = 16
logger = logging.getLogger(__name__)

cwe_map = {
    "CWE-77": [
        0,
        "Improper Neutralization of Special Elements used in a Command ('Command Injection')",
        "class",
        [0, 1, 0, 0, 0, 0],
    ],
    "CWE-20": [1, "Improper Input Validation", "class", [0, 1, 0, 0, 0, 0]],
    "CWE-682": [2, "Incorrect Calculation", "pillar", [0, 0, 0, 0, 0, 1]],
    "CWE-78": [
        3,
        "Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-362": [
        4,
        "Concurrent Execution using Shared Resource with Improper Synchronization ('Race Condition')",
        "class",
        [0, 1, 0, 0, 0, 0],
    ],
    "CWE-754": [
        5,
        "Improper Check for Unusual or Exceptional Conditions",
        "class",
        [0, 1, 0, 0, 0, 0],
    ],
    "CWE-476": [6, "NULL Pointer Dereference", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-287": [7, "Improper Authentication", "class", [0, 1, 0, 0, 0, 0]],
    "CWE-269": [8, "Improper Privilege Management", "class", [0, 1, 0, 0, 0, 0]],
    "CWE-59": [
        9,
        "Improper Link Resolution Before File Access ('Link Following')",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-18": [10, "Improper Sanitization of Filename", "category", [1, 0, 0, 0, 0, 0]],
    "CWE-264": [11, "Improper Access Control", "category", [1, 0, 0, 0, 0, 0]],
    "CWE-416": [12, "Use After Free", "variant", [0, 0, 1, 0, 0, 0]],
    "CWE-79": [
        13,
        "Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-617": [14, "Reachable Assertion", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-399": [15, "Resource Exhaustion", "deprecated", [0, 0, 0, 0, 1, 0]],
    "CWE-125": [16, "Out-of-bounds Read", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-22": [
        17,
        "Improper Limitation of a Pathname to a Restricted Directory ('Path Traversal')",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-285": [18, "Improper Authorization", "class", [0, 1, 0, 0, 0, 0]],
    "CWE-404": [
        19,
        "Improper Resource Shutdown or Release",
        "class",
        [0, 1, 0, 0, 0, 0],
    ],
    "CWE-189": [20, "Numeric Errors", "category", [1, 0, 0, 0, 0, 0]],
    "CWE-369": [21, "Divide By Zero", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-674": [22, "Uncontrolled Recursion", "class", [0, 1, 0, 0, 0, 0]],
    "CWE-190": [23, "Integer Overflow or Wraparound", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-415": [24, "Double Free", "variant", [0, 0, 1, 0, 0, 0]],
    "CWE-835": [25, "Infinite Loop", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-17": [
        26,
        "Improper Handling of Multiple Inputs to a Function",
        "category",
        [1, 0, 0, 0, 0, 0],
    ],
    "CWE-134": [
        27,
        "Use of Externally-Controlled Format String",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-19": [28, "Improper Input Handling", "category", [1, 0, 0, 0, 0, 0]],
    "CWE-254": [29, "Security Features Bypass", "category", [1, 0, 0, 0, 0, 0]],
    "CWE-704": [30, "Incorrect Type Conversion or Cast", "class", [0, 1, 0, 0, 0, 0]],
    "CWE-732": [
        31,
        "Incorrect Permission Assignment for Critical Resource",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-400": [
        32,
        "Uncontrolled Resource Consumption ('Resource Exhaustion')",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-311": [33, "Missing Encryption of Sensitive Data", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-94": [
        34,
        "Improper Control of Generation of Code ('Code Injection')",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-200": [
        35,
        "Exposure of Sensitive Information to an Unauthorized Actor",
        "base",
        [0, 0, 0, 1, 0, 0],
    ],
    "CWE-388": [
        36,
        "Improper Handling of Exceptional Conditions",
        "deprecated",
        [0, 0, 0, 0, 1, 0],
    ],
    "CWE-772": [
        37,
        "Missing Release of Resource after Effective Lifetime",
        "variant",
        [0, 0, 1, 0, 0, 0],
    ],
    "CWE-834": [38, "Excessive Iteration", "variant", [0, 0, 1, 0, 0, 0]],
    "CWE-119": [
        39,
        "Improper Restriction of Operations within the Bounds of a Memory Buffer",
        "class",
        [0, 1, 0, 0, 0, 0],
    ],
    "CWE-787": [40, "Out-of-bounds Write", "base", [0, 0, 0, 1, 0, 0]],
    "CWE-284": [41, "Improper Access Control", "deprecated", [0, 0, 0, 0, 1, 0]],
    "CWE-310": [42, "Cryptographic Issues", "category", [1, 0, 0, 0, 0, 0]],
    "CWE-358": [
        43,
        "Improperly Implemented Security Check for Certificate Validity or Revocation",
        "variant",
        [0, 0, 1, 0, 0, 0],
    ],
}

class InputFeatures(object):
    def __init__(
        self,
        example_id,
        source_ids,
        position_idx,
        dfg_to_code,
        dfg_to_dfg,
        source_mask,
        labels,
        groups
    ):
        self.example_id = example_id
        self.source_ids = source_ids
        self.position_idx = position_idx
        self.dfg_to_code = dfg_to_code
        self.dfg_to_dfg = dfg_to_dfg
        self.source_mask = source_mask
        self.labels = labels
        self.groups = groups


class TextDataset(Dataset):
    def __init__(self, tokenizer, args, cwe_label_map, group_label_map, file_type="train",dataset="json"):
        self.args = args
        self.cwe_label_map = cwe_label_map
        if file_type == "train":
            file_path = args.train_data_file
        elif file_type == "eval":
            file_path = args.eval_data_file
        elif file_type == "test":
            file_path = args.test_data_file
        self.examples = []
        df = pd.read_json(file_path)
        funcs = df["func"].tolist()
        if args.data_type == "cwe":
            cwe_labels = df["cwe"].tolist()
            groups = [cwe_map[cwe][3] for cwe in cwe_labels]
            label = [cwe_label_map[cwe][1] for cwe in cwe_labels]
        if args.data_type == "vul":
            vul_labels = df["vul"].tolist()
            label = [[1,0] if l == 1 else [0,1] for l in vul_labels]
            groups = [[1, 0, 0, 0, 0, 0] for _ in range(len(funcs))]
        self.examples = convert_examples_to_features(
            funcs, label, groups, tokenizer, args
        )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, item):
        # calculate graph-guided masked function
        attn_mask = np.zeros(
            (self.args.block_size, self.args.block_size), dtype=np.bool_
        )
        # calculate begin index of node and max length of input
        node_index = sum([i > 1 for i in self.examples[item].position_idx])
        max_length = sum([i != 1 for i in self.examples[item].position_idx])
        # sequence can attend to sequence
        attn_mask[:node_index, :node_index] = True
        # special tokens attend to all tokens
        for idx, i in enumerate(self.examples[item].source_ids):
            if i in [0, 2]:
                attn_mask[idx, :max_length] = True
        # nodes attend to code tokens that are identified from
        for idx, (a, b) in enumerate(self.examples[item].dfg_to_code):
            if a < node_index and b < node_index:
                attn_mask[idx + node_index, a:b] = True
                attn_mask[a:b, idx + node_index] = True
        # nodes attend to adjacent nodes
        for idx, nodes in enumerate(self.examples[item].dfg_to_dfg):
            for a in nodes:
                if a + node_index < len(self.examples[item].position_idx):
                    attn_mask[idx + node_index, a + node_index] = True

        return (
            torch.tensor(self.examples[item].source_ids),
            torch.tensor(self.examples[item].source_mask),
            torch.tensor(self.examples[item].position_idx),
            torch.tensor(attn_mask),
            torch.tensor(self.examples[item].labels).float(),
            torch.tensor(self.examples[item].groups).float(),
        )


def convert_examples_to_features(examples, labels, groups, tokenizer, args):
    features = []
    for example_index, example in enumerate(tqdm(examples, total=len(examples))):
        ##extract data flow
        code_tokens, dfg = extract_dataflow(example, parsers["c_sharp"], "c_sharp")
        code_tokens = [
            tokenizer.tokenize("@ " + x)[1:] if idx != 0 else tokenizer.tokenize(x)
            for idx, x in enumerate(code_tokens)
        ]
        ori2cur_pos = {}
        ori2cur_pos[-1] = (0, 0)
        for i in range(len(code_tokens)):
            ori2cur_pos[i] = (
                ori2cur_pos[i - 1][1],
                ori2cur_pos[i - 1][1] + len(code_tokens[i]),
            )
        code_tokens = [y for x in code_tokens for y in x]

        # truncating
        code_tokens = code_tokens[: args.block_size - 3][: 512 - 3]
        source_tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
        source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
        position_idx = [
            i + tokenizer.pad_token_id + 1 for i in range(len(source_tokens))
        ]
        dfg = dfg[: args.block_size - len(source_tokens)]
        source_tokens += [x[0] for x in dfg]
        position_idx += [0 for x in dfg]
        source_ids += [tokenizer.unk_token_id for x in dfg]
        padding_length = args.block_size - len(source_ids)
        position_idx += [tokenizer.pad_token_id] * padding_length
        source_ids += [tokenizer.pad_token_id] * padding_length
        source_mask = [1] * (len(source_tokens))
        source_mask += [0] * padding_length

        # reindex
        reverse_index = {}
        for idx, x in enumerate(dfg):
            reverse_index[x[1]] = idx
        for idx, x in enumerate(dfg):
            dfg[idx] = x[:-1] + (
                [reverse_index[i] for i in x[-1] if i in reverse_index],
            )
        dfg_to_dfg = [x[-1] for x in dfg]
        dfg_to_code = [ori2cur_pos[x[1]] for x in dfg]
        length = len([tokenizer.cls_token])
        dfg_to_code = [(x[0] + length, x[1] + length) for x in dfg_to_code]

        features.append(
            InputFeatures(
                example_index,
                source_ids,
                position_idx,
                dfg_to_code,
                dfg_to_dfg,
                source_mask,
                labels[example_index],
                groups[example_index]
            )
        )
    return features


def extract_dataflow(code, parser, lang):
    # remove comments
    try:
        code = remove_comments_and_docstrings(code, lang)
    except:
        pass
    # obtain dataflow
    if lang == "php":
        code = "<?php" + code + "?>"
    try:
        tree = parser[0].parse(bytes(code, "utf8"))
        root_node = tree.root_node
        tokens_index = tree_to_token_index(root_node)
        code = code.split("\n")
        code_tokens = [index_to_code_token(x, code) for x in tokens_index]
        index_to_code = {}
        for idx, (index, code) in enumerate(zip(tokens_index, code_tokens)):
            index_to_code[index] = (idx, code)
        try:
            DFG, _ = parser[1](root_node, index_to_code, {})
        except:
            DFG = []
        DFG = sorted(DFG, key=lambda x: x[1])
        indexs = set()
        for d in DFG:
            if len(d[-1]) != 0:
                indexs.add(d[1])
            for x in d[-1]:
                indexs.add(x)
        new_DFG = []
        for d in DFG:
            if d[1] in indexs:
                new_DFG.append(d)
        dfg = new_DFG
    except:
        dfg = []
    return code_tokens, dfg


def compute_adjustment(tau, args, train_labels, num_classes):
    """根据训练集类别频率计算 logit adjustment（Menon et al., ICLR 2021）"""
    train_labels = np.asarray(train_labels, dtype=np.int64)
    freq = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    label_freq_array = freq / freq.sum()
    adjustments = np.log(label_freq_array ** tau + 1e-12)
    adjustments = torch.from_numpy(adjustments).float()
    adjustments = adjustments.to(args.device)
    return adjustments

def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

def train(args, train_dataset, model, tokenizer, eval_dataset, cwe_label_map):
    """ Train the model """
    # build dataloader
    # train_sampler = RandomSampler(train_dataset)
    # train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.train_batch_size, num_workers=0)
    train_dataloader = DataLoader(train_dataset, batch_size=args.train_batch_size, num_workers=4, shuffle=True)

    if args.use_logit_adjustment:
        num_classes = len(cwe_label_map) if args.data_type == "cwe" else 2
        train_labels = [int(np.argmax(ex.labels)) for ex in train_dataset.examples]
        logit_adjustment = compute_adjustment(
            tau=args.tau, args=args, train_labels=train_labels, num_classes=num_classes
        )
    else:
        logit_adjustment = None

    args.max_steps = args.epochs * len(train_dataloader)
    # evaluate the model per epoch
    args.save_steps = len(train_dataloader)
    args.warmup_steps = args.max_steps // 5
    model.to(args.device)

    # Prepare optimizer and schedule (linear warmup and decay)
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps,
                                                num_training_steps=args.max_steps)

    # multi-gpu training
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Early stopping parameters
    early_stopping_patience = getattr(args, 'early_stopping_patience', 3)
    early_stopping_metric = 'eval_f1'
    patience_counter = 0
    best_metric = 0
    best_model_state_dict = None

    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.epochs)
    logger.info("  Instantaneous batch size per GPU = %d", args.train_batch_size//max(args.n_gpu, 1))
    logger.info("  Total train batch size = %d",args.train_batch_size*args.gradient_accumulation_steps)
    logger.info("  Gradient Accumulation steps = %d", args.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %d", args.max_steps)
    logger.info("  Early stopping patience = %d", early_stopping_patience)

    global_step=0
    tr_loss, logging_loss, avg_loss, tr_nb, tr_num, train_loss = 0.0, 0.0, 0.0, 0, 0, 0

    model.zero_grad()

    stop_training = False
    for idx in range(args.epochs): 
        if stop_training:
            logger.info("Early stopping triggered. End training at epoch %d.", idx)
            break
        bar = tqdm(train_dataloader, total=len(train_dataloader))
        tr_num = 0
        train_loss = 0
        for step, batch in enumerate(bar):
            source_ids, source_mask, position_idx, attn_mask, labels, groups = [x.to(args.device) for x in batch]
            model.train()

            loss = model(
                source_ids=source_ids,
                position_idx=position_idx,
                attn_mask=attn_mask,
                labels=labels,
                groups=groups,
                logit_adjustment=logit_adjustment
            )

            if args.n_gpu > 1:
                loss = loss.mean()
            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            tr_loss += loss.item()
            tr_num += 1
            train_loss += loss.item()
            if avg_loss == 0:
                avg_loss = tr_loss

            avg_loss = round(train_loss/tr_num,5)
            bar.set_description("epoch {} loss {}".format(idx,avg_loss))

            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()  
                global_step += 1
                output_flag=True
                avg_loss=round(np.exp((tr_loss - logging_loss) /(global_step- tr_nb)),4)

                if global_step % args.save_steps == 0:
                    results = evaluate(args, model, tokenizer, eval_dataset, eval_when_training=True)    

                    # Early stopping logic
                    cur_metric = results.get(early_stopping_metric, 0)
                    if cur_metric >= best_metric:
                        best_metric = cur_metric
                        patience_counter = 0
                        logger.info("  "+"*"*20)  
                        logger.info("  Best Acc:%s",round(best_metric,4))
                        logger.info("  "+"*"*20)                          
                        # Save model checkpoint
                        output_dir = args.output_dir
                        if not os.path.exists(output_dir):
                            os.makedirs(output_dir)
                        model_to_save = model.module if hasattr(model,'module') else model
                        checkpoint_name = f"{results[early_stopping_metric]:.4f}.bin"
                        output_dir = os.path.join(output_dir, checkpoint_name)
                        torch.save(model_to_save.state_dict(), output_dir)
                        logger.info("Saving model checkpoint to %s", output_dir)
                    else:
                        patience_counter += 1
                        logger.info("Early stopping patience counter: %d/%d", patience_counter, early_stopping_patience)
                        if patience_counter >= early_stopping_patience:
                            logger.info("Early stopping: no improvement after %d checkpoints. Stopping training.", early_stopping_patience)
                            stop_training = True
                            break


def evaluate(args, model, tokenizer, eval_dataset, eval_when_training=False):
    # build dataloader
    # eval_sampler = SequentialSampler(eval_dataset)
    # eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler,batch_size=args.eval_batch_size,num_workers=0)
    eval_dataloader = DataLoader(eval_dataset, batch_size=args.eval_batch_size, num_workers=4, shuffle=False)
    # multi-gpu evaluate
    if args.n_gpu > 1 and eval_when_training is False:
        model = torch.nn.DataParallel(model)

    # Eval!
    logger.info("***** Running evaluation *****")
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    model.eval()
    y_preds=[]  
    y_trues=[]
    for batch in eval_dataloader:
        source_ids, source_mask, position_idx, att_mask, labels, groups = [
            x.to(args.device) for x in batch
        ]
        with torch.no_grad():
            prob = model(
                source_ids=source_ids,
                position_idx=position_idx,
                attn_mask=att_mask,
                labels=None,
                groups=None
            )
            y_preds += list((np.argmax(prob.cpu().numpy(), axis=1)))
            y_trues += list((np.argmax(labels.cpu().numpy(), axis=1)))
    # calculate scores
    avg = "binary" if args.data_type == "vul" else "weighted"
    acc = accuracy_score(y_trues, y_preds)
    precision = precision_score(y_trues, y_preds, average=avg,pos_label=0)
    recall = recall_score(y_trues, y_preds, average=avg,pos_label=0)
    f1 = f1_score(y_trues, y_preds, average=avg,pos_label=0)
    result = {
        "eval_acc": float(acc),
        "eval_precision": float(precision),
        "eval_recall": float(recall),
        "eval_f1": float(f1),
    }
    
    logger.info("***** Eval results *****")
    for key in result.keys():
        logger.info("  %s = %s", key, str(round(result[key],4)))
    # logger.info("  Confusion Matrix:")
    # cm = confusion_matrix(y_trues, y_preds)
    # for i in range(len(cm)):
    #     logger.info("    %d: %s", i, str(cm[i]))
    return result

def test(args, model, tokenizer, test_dataset):
    # build dataloader
    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.eval_batch_size, num_workers=0)
    # test_dataloader = DataLoader(test_dataset, batch_size=args.eval_batch_size, num_workers=4, shuffle=True)

    # multi-gpu evaluate
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Eval!
    logger.info("***** Running Test *****")
    logger.info("  Num examples = %d", len(test_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)

    model.eval()
    y_preds=[]  
    y_trues=[]
    for batch in test_dataloader:
        source_ids, source_mask, position_idx, att_mask, labels, groups = [x.to(args.device) for x in batch]

        with torch.no_grad():
            prob = model(
                source_ids=source_ids,
                position_idx=position_idx,
                attn_mask=att_mask,
                labels=None,
                groups=None
            )
            y_preds += list((np.argmax(prob.cpu().numpy(), axis=1)))
            y_trues += list((np.argmax(labels.cpu().numpy(), axis=1)))
    # calculate scores
    avg = "binary" if args.data_type == "vul" else "macro"
    test_acc = round(float(accuracy_score(y_trues, y_preds)), 4)
    test_precision = round(float(precision_score(y_trues, y_preds, average=avg,pos_label=0)), 4)
    test_recall = round(float(recall_score(y_trues, y_preds, average=avg,pos_label=0)), 4)
    test_f1 = round(float(f1_score(y_trues, y_preds, average=avg,pos_label=0)), 4)
    result = {
        "test_accuracy": test_acc,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1,
    }

    logger.info("***** Test results *****")
    for key in result.keys():
        logger.info("  %s = %s", key, str(round(result[key],4)))
    # logger.info("  Confusion Matrix:")
    # cm = confusion_matrix(y_trues, y_preds)
    # for i in range(len(cm)):
    #     logger.info("    %d: %s", i, str(cm[i]))

    return y_trues, y_preds

def str2bool(v):
    """Parse boolean command-line values such as True/False/1/0."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")

def main():
    parser = argparse.ArgumentParser()
    ## Required parameters
    parser.add_argument("--train_data_file", default=None, type=str)
    parser.add_argument("--eval_data_file", default=None, type=str)
    parser.add_argument("--test_data_file", default=None, type=str)
    parser.add_argument("--output_dir", default=None, type=str,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--use_logit_adjustment", nargs="?", const=True, type=str2bool, default=False,
                        help="Whether to use logit adjustment (True/False; bare flag means True)")
    parser.add_argument("--use_focal_loss", nargs="?", const=True, type=str2bool, default=False,
                        help="Whether to use focal loss (True/False; bare flag means True)")
    parser.add_argument("--focal_alpha", default=0.25, type=float,
                        help="Alpha of focal loss.")
    parser.add_argument("--focal_gamma", default=2.0, type=float,
                        help="Gamma of focal loss.")
    parser.add_argument("--tau", default=1, type=float,
                        help="Temperature for logit adjustment.")
    parser.add_argument("--epsilon", default=5e-5, type=float,
                        help="FGSM/PGD perturbation coefficient.")
    parser.add_argument("--lambda_adv", default=0.1, type=float,
                        help="Weight of the adversarial training loss.")
    parser.add_argument("--pgd_k", default=3, type=int,
                        help="Number of PGD iterations.")
    parser.add_argument("--pgd_alpha", default=1e-5, type=float,
                        help="PGD step size.")
    parser.add_argument("--contrastive_tau", default=0.1, type=float,
                        help="Temperature of the contrastive (InfoNCE) loss (model's tau).")
    parser.add_argument("--loss_alpha", default=0.1, type=float,
                        help="Weight of the hierarchical (CWE group) classification loss (model's alpha).")
    ## Other parameters
    parser.add_argument("--model_type", default="bert", type=str,
                        help="The model architecture to be fine-tuned.")
    parser.add_argument("--block_size", default=512, type=int,
                        help="Optional input sequence length after tokenization."
                             "The training dataset will be truncated in block of this size for training."
                             "Default to the model max input length for single sentence inputs (take into account special tokens).")

    parser.add_argument("--model_name", default="model.bin", type=str,
                        help="Saved model name.")
    parser.add_argument("--model_name_or_path", default=None, type=str,
                        help="The model checkpoint for weights initialization.")
    parser.add_argument("--config_name", default="", type=str,
                        help="Optional pretrained config name or path if not the same as model_name_or_path")
    parser.add_argument("--use_non_pretrained_model", action='store_true', default=False,
                        help="Whether to use non-pretrained model.")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Optional pretrained tokenizer name or path if not the same as model_name_or_path")
    parser.add_argument("--dataset", default="diversevul", type=str)
    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the dev set.")

    parser.add_argument("--evaluate_during_training", action='store_true',
                        help="Run evaluation during training at each logging step.")
    parser.add_argument("--do_token_level_eval", default=False, action='store_true',
                        help="Whether to do local explanation. ") 
    parser.add_argument("--reasoning_method", default="attention", type=str,
                        help="Should be one of 'attention', 'shap', 'lime', 'lig'")

    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--eval_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--weight_decay", default=0.0, type=float,
                        help="Weight deay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform. Override num_train_epochs.")
    parser.add_argument("--warmup_steps", default=0, type=int,
                        help="Linear warmup over warmup_steps.")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--epochs', type=int, default=1,
                        help="training epochs")
    parser.add_argument("--hidden_size", default=256, type=int, help="hidden size.")
    parser.add_argument("--num_GNN_layers", default=2, type=int, help="num GNN layers.")
    parser.add_argument(
        "--att_op",
        default="mul",
        type=str,
        help="using attention operation for attention: mul, sum, concat",
    )
    parser.add_argument(
        "--window_size", default=3, type=int, help="window_size to build graph"
    )
    parser.add_argument(
        "--early_stopping_patience", default=3, type=int, help="Number of evaluations after which training will stop if no improvement."
    )
    parser.add_argument("--data_type", default="cwe", type=str, help="cwe or vul")
    parser.add_argument("--device", default="cuda:0", type=str, help="cuda or cpu")
    parser.add_argument("--use_adversarial", type=str2bool, default=False,
                        help="Whether to use adversarial training")
    parser.add_argument("--use_contrastive", type=str2bool, default=False,
                        help="Whether to use contrastive learning")
    parser.add_argument("--use_hierarchical", type=str2bool, default=False,
                        help="Whether to use hierarchical (CWE group) classification")
    parser.add_argument("--use_pgd", type=str2bool, default=False,
                        help="Whether to use PGD instead of FGSM for adversarial training")
    parser.add_argument("--use_dpcnn", type=str2bool, default=False,
                        help="Whether to fuse DPCNN features")

    args = parser.parse_args()
    # Setup CUDA, GPU
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.n_gpu = 1
    args.device = device

    with open("../data/cwe_label_map.pkl", "rb") as f:
        cwe_label_map = pickle.load(f)
    group_label_map = {"category": 0, "class": 1, "variant": 2, "base": 3, "deprecated": 4, "pillar": 5}
    # Setup logging
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',datefmt='%m/%d/%Y %H:%M:%S',level=logging.INFO)
    logger.warning("device: %s, n_gpu: %s",device, args.n_gpu,)
    # Set seed
    set_seed(args)
    tokenizer = RobertaTokenizer.from_pretrained(args.tokenizer_name)
    codebert = RobertaModel.from_pretrained(args.model_name_or_path)
    codebert.resize_token_embeddings(len(tokenizer))

    num_class=len(cwe_label_map) if args.data_type=="cwe" else 2

    model = Model(encoder=codebert, tokenizer=tokenizer, args=args, num_class=num_class)

    logger.info("Training/evaluation parameters %s", args)
    # Training
    if args.do_train:
        # 检查是否有已有的模型检查点，如果有则加载继续训练
        checkpoint_path = os.path.join(args.output_dir, args.model_name)
        if os.path.exists(checkpoint_path):
            logger.info("Loading model from checkpoint: %s", checkpoint_path)
            model.load_state_dict(torch.load(checkpoint_path, map_location=args.device))
            model.to(args.device)
        logger.info("***** Loading training datasets *****")
        train_dataset = TextDataset(tokenizer, args, cwe_label_map, group_label_map, file_type='train',dataset=args.dataset)
        logger.info("***** Loading evaluation datasets *****")
        eval_dataset = TextDataset(
            tokenizer,
            args,
            cwe_label_map,
            group_label_map,
            file_type="eval",
            dataset=args.dataset
        )
        train(args, train_dataset, model, tokenizer, eval_dataset, train_dataset.cwe_label_map)
    # Evaluation
    results = {}
    if args.do_test:
        output_dir = os.path.join(args.output_dir, args.model_name)
        model.load_state_dict(torch.load(output_dir, map_location=args.device))
        model.to(args.device)
        logger.info("***** Loading test datasets *****")
        test_dataset = TextDataset(
            tokenizer,
            args,
            cwe_label_map,
            group_label_map,
            file_type="test",
            dataset=args.dataset
        )
        y_trues, y_preds = test(args, model, tokenizer, test_dataset)
    return results

if __name__ == "__main__":
    main()
