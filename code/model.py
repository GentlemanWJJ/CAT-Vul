# -*- coding: utf-8 -*-
from pyexpat import features
import torch
import torch.nn as nn
import torch.nn.functional as F

from focal_loss import FocalLoss

class Model(nn.Module):

    def __init__(
        self, encoder, tokenizer, args, num_class
    ):
        super(Model, self).__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.args = args
        self.emb_dim = encoder.config.hidden_size
        self.dim_channel=256
        self.hidden_size=768
        self.use_dpcnn = getattr(args, "use_dpcnn", False)  # 是否使用DPCNN特征
        self.use_adversarial = getattr(args, "use_adversarial", False)  # 是否使用对抗训练
        self.use_contrastive = getattr(args, "use_contrastive", False)  # 是否使用对比学习
        self.use_hierarchical = getattr(args, "use_hierarchical", False)  # 是否使用层次分类
        self.use_pgd = getattr(args, "use_pgd", False)  # 是否使用PGD对抗训练（否则FGSM）
        self.epsilon = getattr(args, "epsilon", 5e-5)  # FGSM/PGD扰动系数
        self.lambda_adv = getattr(args, "lambda_adv", 0.1)  # 对抗训练损失权重
        self.pgd_k = getattr(args, "pgd_k", 3)  # PGD迭代步数
        self.pgd_alpha = getattr(args, "pgd_alpha", 1e-5)  # PGD单步步长
        self.tau = getattr(args, "contrastive_tau", 0.1)  # 对比学习温度系数τ
        self.alpha = getattr(args, "loss_alpha", 0.1)   # 层次分类损失权重α
        self.use_focal_loss = getattr(args, "use_focal_loss", False)  # 是否使用Focal Loss
        self.focal_alpha = getattr(args, "focal_alpha", 0.25)  # Focal Loss alpha
        self.focal_gamma = getattr(args, "focal_gamma", 2.0)  # Focal Loss gamma
        self.focal_loss_fct = (
            FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma, reduction="mean")
            if self.use_focal_loss else None
        )
        self.conv_region = nn.Conv2d(1, self.dim_channel, (3, self.emb_dim), stride=1)
        self.conv = nn.Conv2d(self.dim_channel, self.dim_channel, (3, 1), stride=1)
        self.max_pool = nn.MaxPool2d(kernel_size=(3, 1), stride=2)
        self.padding1 = nn.ZeroPad2d((0, 0, 1, 1))  # top bottom
        self.padding2 = nn.ZeroPad2d((0, 0, 0, 1))  # bottom
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.bn_1 = nn.BatchNorm2d(num_features=self.dim_channel)
        self.bn_2 = nn.BatchNorm2d(num_features=self.dim_channel)

        # 门控融合相关层
        self.fc_dpcnn_proj = nn.Linear(self.dim_channel, self.hidden_size)  # 将DPCNN特征投影到GCB维度
        self.fc_gate = nn.Linear(self.hidden_size * 2, self.hidden_size)     # 门控权重计算
        
        # 更新全连接层：使用融合后的单一维度
        self.fc_labels = nn.Linear(self.hidden_size, num_class)
        self.fc_groups = nn.Linear(self.hidden_size, 6)

    def dpcnn_forward(self, x):
        x = x.unsqueeze(1) 
        x = self.conv_region(x) 

        x = self.padding1(x)  # [batch_size, dim_channel, seq_len, 1]
        x = self.bn_1(x)
        x = self.relu(x)
        x = self.conv(x)  # [batch_size, dim_channel, seq_len-3+1, 1]
        x = self.padding1(x)  # [batch_size, dim_channel, seq_len, 1]
        x = self.bn_2(x)
        x = self.relu(x)
        x = self.conv(x)  # [batch_size, dim_channel, seq_len-3+1, 1]
        while x.size()[2] > 2:
            x = self.block(x)
        x = x.squeeze()  # [batch_size, dim_channel]
        x = self.dropout(x)
        return x

    def block(self, x):
        x = self.padding2(x)
        px = self.max_pool(x)

        x = self.padding1(px)
        x = nn.functional.relu(x)
        x = self.conv(x)

        x = self.padding1(x)
        x = nn.functional.relu(x)
        x = self.conv(x)

        # Short Cut
        x = x + px
        return x
    
    def gated_fusion(self, dpcnn_feat, gcb_feat):
        """
        门控融合机制：动态融合DPCNN和GCB特征
        :param dpcnn_feat: DPCNN提取的特征 [batch_size, dim_channel]
        :param gcb_feat: GCB提取的特征 [batch_size, hidden_size]
        :return: 融合后的特征 [batch_size, hidden_size]
        """
        # 将DPCNN特征投影到GCB维度
        dpcnn_proj = self.fc_dpcnn_proj(dpcnn_feat)  # [batch_size, hidden_size]
        
        # 计算门控权重
        concat_feat = torch.cat([dpcnn_proj, gcb_feat], dim=1)  # [batch_size, hidden_size * 2]
        gate = torch.sigmoid(self.fc_gate(concat_feat))  # [batch_size, hidden_size]
        
        # 门控融合: output = gate * dpcnn_proj + (1 - gate) * gcb_feat
        fused_feat = gate * dpcnn_proj + (1 - gate) * gcb_feat
        
        return fused_feat

    def InfoNCE(self, clean_feat, adv_feat, group_ids=None):
        """
        InfoNCE 对比损失：
        - 正样本对: (clean_feat_i, adv_feat_i)
        - 负样本: 其余样本的 clean / adv 特征
        """
        # clean_feat, adv_feat: [batch_size, hidden_dim]
        batch_size = clean_feat.size(0)
        if batch_size <= 1:
            # batch_size=1 时无法构造负样本，直接返回 0
            return clean_feat.new_tensor(0.0)
        # L2 归一化
        clean_norm = F.normalize(clean_feat, p=2, dim=1)
        adv_norm = F.normalize(adv_feat, p=2, dim=1)
        # 拼接得到 2B 个表示
        reps = torch.cat([clean_norm, adv_norm], dim=0)  # [2B, dim]
        # 相似度矩阵 [2B, 2B]
        sim_matrix = torch.matmul(reps, reps.t()) / self.tau
        # 自身相似度不参与 softmax
        self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=reps.device)
        sim_matrix = sim_matrix.masked_fill(self_mask, float("-inf"))
        # ---------- 情况一：无 group_ids，退化为原始 InfoNCE ----------
        if group_ids is None:
            # 每一行的正样本索引：
            # 前 B 行的正样本是对应的 adv（索引 +B）
            # 后 B 行的正样本是对应的 clean（索引 -B）
            pos_indices = torch.arange(2 * batch_size, device=reps.device)
            pos_indices[:batch_size] += batch_size
            pos_indices[batch_size:] -= batch_size
            loss_ctr = F.cross_entropy(sim_matrix, pos_indices)
            return loss_ctr
        # ---------- 情况二：使用粗标签的 Supervised Contrastive ----------
        # group_ids: [batch_size] 或 one-hot [batch_size, num_groups]
        if group_ids.dim() > 1:
            group_ids = group_ids.argmax(-1)

        group_ids = group_ids.view(-1, 1)  # [B, 1]
        labels = torch.cat([group_ids, group_ids], dim=0)  # [2B, 1]

        # 构造正样本掩码：同一粗类别且非自身
        label_mask = torch.eq(labels, labels.T).to(sim_matrix.device)  # [2B, 2B]
        positives_mask = label_mask & (~self_mask)

        # 为了数值稳定，减去每行的最大值
        logits = sim_matrix
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # 计算分母：对所有非自身样本求 exp 并求和
        exp_logits = torch.exp(logits) * (~self_mask).float()
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

        # 自位置在 sim_matrix 中被置为 -inf，若非正样本位置直接参与乘法，
        # 0 * -inf 会产生 NaN；这里先把非正样本位置置 0
        log_prob = log_prob.masked_fill(~positives_mask, 0.0)

        # 只在正样本位置求平均 log_prob
        positives_count = positives_mask.sum(dim=1)
        # 避免除 0：没有正样本的 anchor 其损失视为 0
        positives_count = positives_count.clamp(min=1)
        mean_log_prob_pos = log_prob.sum(dim=1) / positives_count

        loss_ctr = -mean_log_prob_pos.mean()
        return loss_ctr

    def classification_loss(self, logits, labels):
        """细粒度分类损失：启用时使用 Focal Loss，否则使用交叉熵。"""
        if self.focal_loss_fct is not None:
            return self.focal_loss_fct(logits, labels)
        return F.cross_entropy(logits, labels)

    def pgd_attack(self, embeddings, attn_mask, position_idx, labels, groups, hierarchical, use_dpcnn, logit_adjustment=None):
        """
        PGD对抗攻击:多步迭代生成对抗样本
        - 初始化扰动 delta = 0
        - 迭代 K 步:计算梯度 -> 更新扰动 -> 投影到 epsilon 球内
        - 返回对抗样本的 embedding
        """
        delta = torch.zeros_like(embeddings, requires_grad=True)
        
        for _ in range(self.pgd_k):
            adv_embeddings = embeddings + delta
            adv_features_dpcnn = self.dpcnn_forward(adv_embeddings) if use_dpcnn else None
            adv_features_gcb = self.encoder(
                inputs_embeds=adv_embeddings, 
                attention_mask=attn_mask, 
                position_ids=position_idx
            ).last_hidden_state
            adv_features = self.gated_fusion(adv_features_dpcnn, adv_features_gcb[:, 0, :]) if use_dpcnn else adv_features_gcb[:, 0, :]
            adv_logits = self.fc_labels(adv_features)
            if logit_adjustment is not None:
                adv_logits = adv_logits + logit_adjustment

            loss_adv = self.classification_loss(adv_logits, labels)
            if hierarchical:
                adv_groups_logits = self.fc_groups(adv_features)
                groups_loss_adv = nn.CrossEntropyLoss()(adv_groups_logits, groups.argmax(-1))
                loss_adv = self.alpha * groups_loss_adv + (1.0 - self.alpha) * loss_adv
            
            grad = torch.autograd.grad(loss_adv, delta, create_graph=False)[0]
            grad_norm = torch.norm(grad, p=2, dim=-1, keepdim=True) + 1e-8
            grad_normalized = grad / grad_norm
            
            with torch.no_grad():
                delta.data.add_(self.pgd_alpha * grad_normalized)
                delta.data.clamp_(-self.epsilon, self.epsilon)
        
        return embeddings + delta

    def forward(self, source_ids, position_idx, attn_mask, labels, groups,
                logit_adjustment=None):
        """
        支持可配置的对抗训练、对比学习和层次分类。
        各模块开关由实例属性 self.use_adversarial / self.use_contrastive /
        self.use_hierarchical / self.use_pgd / self.use_dpcnn 控制（在 __init__ 中由 args 初始化）。

        参数说明:
        - source_ids, position_idx, attn_mask: 输入特征
        - labels, groups: 标签数据
        - logit_adjustment: 类别 logit 偏移 [num_class]，用于长尾 logit adjustment（仅作用于分类损失）

        """
        nodes_mask = position_idx.eq(0)
        token_mask = position_idx.ge(2)
        inputs_embeddings = self.encoder.embeddings.word_embeddings(source_ids)
        nodes_to_token_mask = nodes_mask[:, :, None] & token_mask[:, None, :] & attn_mask
        nodes_to_token_mask = (
            nodes_to_token_mask / (nodes_to_token_mask.sum(-1) + 1e-10)[:, :, None]
        )
        avg_embeddings = torch.einsum(
            "abc,acd->abd", nodes_to_token_mask, inputs_embeddings
        )
        embeddings = (
            inputs_embeddings * (~nodes_mask)[:, :, None]
            + avg_embeddings * nodes_mask[:, :, None]
        )
        features_dpcnn = self.dpcnn_forward(embeddings) if self.use_dpcnn else None
        features_gcb = self.encoder(inputs_embeds=embeddings, attention_mask=attn_mask, position_ids=position_idx).last_hidden_state
        features = self.gated_fusion(features_dpcnn, features_gcb[:, 0, :]) if self.use_dpcnn else features_gcb[:, 0, :]
        logits = self.fc_labels(features)
        if labels is None:
            return F.softmax(logits, dim=-1)

        # Logit adjustment（长尾分布校正，参考 Menon et al., ICLR 2021）
        if logit_adjustment is not None:
            logits = logits + logit_adjustment

        # 基础分类损失
        loss_fct = nn.CrossEntropyLoss()
        loss = self.classification_loss(logits, labels)
        
        # 层次分类损失 (可选)
        if self.use_hierarchical:
            group_logits = self.fc_groups(features)
            groups_loss = loss_fct(group_logits, groups.argmax(-1))
            loss = self.alpha * groups_loss + (1.0 - self.alpha) * loss

        # 如果不启用对抗训练，直接返回
        if not self.use_adversarial:
            return loss

        # 生成对抗样本
        if self.use_pgd:
            # PGD 对抗训练
            adv_embeddings = self.pgd_attack(embeddings, attn_mask, position_idx, labels, groups, hierarchical=self.use_hierarchical, use_dpcnn=self.use_dpcnn, logit_adjustment=logit_adjustment)
        else:
            # FGSM 对抗训练
            grads = torch.autograd.grad(
                loss, embeddings, retain_graph=True, create_graph=False
            )[0]
            grads_norm = torch.norm(grads, p=2, dim=-1, keepdim=True) + 1e-8
            adv_embeddings = embeddings + self.epsilon * grads / grads_norm

        # 对抗样本前向
        adv_features_dpcnn = self.dpcnn_forward(adv_embeddings) if self.use_dpcnn else None
        adv_features_gcb = self.encoder(inputs_embeds=adv_embeddings, attention_mask=attn_mask, position_ids=position_idx).last_hidden_state
        adv_features = self.gated_fusion(adv_features_dpcnn, adv_features_gcb[:, 0, :]) if self.use_dpcnn else adv_features_gcb[:, 0, :]
        adv_logits = self.fc_labels(adv_features)
        if logit_adjustment is not None:
            adv_logits = adv_logits + logit_adjustment
        loss_adv = self.classification_loss(adv_logits, labels)
        
        # 对抗样本的层次分类损失 (可选)
        if self.use_hierarchical:
            adv_groups_logits = self.fc_groups(adv_features)
            groups_loss_adv = loss_fct(adv_groups_logits, groups.argmax(-1))
            loss_adv = self.alpha * groups_loss_adv + (1.0 - self.alpha) * loss_adv

        # 对比学习损失 (可选)
        if self.use_contrastive:
            loss_ctr = self.InfoNCE(features, adv_features, group_ids=groups if self.use_hierarchical else None)
            # 总损失：基础损失 + 对抗损失 + 对比学习损失
            loss = (1 - self.lambda_adv) * 0.5 * (loss + loss_adv) + self.lambda_adv * loss_ctr
        else:
            # 仅使用基础损失和对抗损失的平均
            loss = 0.5 * (loss + loss_adv)
        
        return loss

