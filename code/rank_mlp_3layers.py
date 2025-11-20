import argparse
import os
import random
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, ndcg_score
import torch
import numpy as np


from utils import Logger, evaluate, gen_sub

warnings.filterwarnings('ignore')

seed = 2020
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# 命令行参数
parser = argparse.ArgumentParser(description='MLP 排序')
parser.add_argument('--mode', default='valid')
parser.add_argument('--logfile', default='test.log')

args = parser.parse_args()

mode = args.mode
logfile = args.logfile

# 初始化日志
os.makedirs('../user_data/log', exist_ok=True)
log = Logger(f'../user_data/log/{logfile}').logger
log.info(f'MLP 排序，mode: {mode}')


class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),  # 新增加的层，输入维度到512个神经元
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),  # 更高的dropout比率
            nn.Linear(512, 256),  # 原有的256维隐藏层
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),  # 更高的dropout比率
            nn.Linear(256, 128),  # 原有的128维隐藏层
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),  # 更高的dropout比率
            nn.Linear(128, 1)  # 输出层
        )

    def forward(self, x):
        # x: (batch, input_dim)
        return self.net(x).squeeze(1)



# ===== 单折训练函数 =====
def train_one_fold(fold_id, X_train, y_train, X_val, y_val, device):
    # 1. 标准化（树模型不需要，MLP 很需要）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # 2. 转成 tensor
    X_train_tensor = torch.from_numpy(X_train_scaled.astype('float32')).to(device)
    y_train_tensor = torch.from_numpy(y_train.astype('float32')).to(device)
    X_val_tensor = torch.from_numpy(X_val_scaled.astype('float32')).to(device)
    y_val_tensor = torch.from_numpy(y_val.astype('float32')).to(device)

    train_ds = TensorDataset(X_train_tensor, y_train_tensor)
    val_ds = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_ds, batch_size=4096, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8192, shuffle=False, num_workers=0)

    # 3. 建模
    model = MLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_f1 = 0.0
    patience = 3  # 等待多少个epoch后没有提升则停止
    wait = 0
    num_epochs = 20  # 可以自己调

    for epoch in range(1, num_epochs + 1):
        # ---- train ----
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_ds)

        # ---- valid ----
        model.eval()
        val_preds = []
        with torch.no_grad():
            for xb, _ in val_loader:
                logits = model(xb)
                prob = torch.sigmoid(logits)
                val_preds.append(prob.cpu().numpy())
        val_preds = np.concatenate(val_preds)

        # 计算AUC, Precision, Recall, F1
        val_auc = roc_auc_score(y_val, val_preds)
        val_preds_binary = (val_preds >= 0.5).astype(int)
        precision = precision_score(y_val, val_preds_binary)
        recall = recall_score(y_val, val_preds_binary)
        f1 = f1_score(y_val, val_preds_binary)

        # 计算NDCG
        val_preds_ranked = np.argsort(val_preds)  # 排序
        y_val_ranked = np.argsort(y_val)  # 排序
        ndcg = ndcg_score([y_val_ranked], [val_preds_ranked])

        # 打印或记录这些指标
        log.debug(f'Fold {fold_id + 1}, epoch {epoch}, '
                  f'train_loss={train_loss:.4f}, val_auc={val_auc:.6f}, '
                  f'precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}, ndcg={ndcg:.4f}')

        # 简单 early stopping
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = model.state_dict()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                log.debug(f'Fold {fold_id + 1} early stop at epoch {epoch}')
                break

    # 恢复到最佳权重
    model.load_state_dict(best_state)

    return model, scaler



def train_model(df_feature, df_query):
    df_train = df_feature[df_feature['label'].notnull()]
    df_test = df_feature[df_feature['label'].isnull()]

    has_test = len(df_test) > 0

    ycol = 'label'
    feature_names = list(
        filter(
            lambda x: x not in [ycol, 'created_at_datetime', 'click_datetime'],
            df_train.columns))
    feature_names.sort()

    log.debug(f'feature num: {len(feature_names)}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f'Use device: {device}')

    oof = []
    df_importance_list = []

    if has_test:
        prediction = df_test[['user_id', 'article_id']].copy()
        prediction['pred'] = 0.0
    else:
        prediction = None

    # 5 折 GroupKFold
    kfold = GroupKFold(n_splits=5)
    for fold_id, (trn_idx, val_idx) in enumerate(
            kfold.split(df_train[feature_names], df_train[ycol], df_train['user_id'])):

        X_train = df_train.iloc[trn_idx][feature_names].fillna(0).values.astype('float32')
        y_train = df_train.iloc[trn_idx][ycol].values.astype('float32')

        X_val = df_train.iloc[val_idx][feature_names].fillna(0).values.astype('float32')
        y_val = df_train.iloc[val_idx][ycol].values.astype('float32')

        log.debug(f'\nFold_{fold_id + 1} Training ================================')

        # 训练一折的模型
        model, scaler = train_one_fold(fold_id, X_train, y_train, X_val, y_val, device)

        # 验证集预测
        X_val_scaled = scaler.transform(X_val)
        X_val_tensor = torch.from_numpy(X_val_scaled.astype('float32')).to(device)
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_prob = torch.sigmoid(val_logits).cpu().numpy()
        pred_val = val_prob

        df_oof = df_train.iloc[val_idx][['user_id', 'article_id', ycol]].copy()
        df_oof['pred'] = pred_val
        oof.append(df_oof)

        # 如果有 test，一并预测
        if has_test:
            X_test = df_test[feature_names].fillna(0).values.astype('float32')
            X_test_scaled = scaler.transform(X_test)
            X_test_tensor = torch.from_numpy(X_test_scaled.astype('float32')).to(device)
            with torch.no_grad():
                test_logits = model(X_test_tensor)
                test_prob = torch.sigmoid(test_logits).cpu().numpy()
            prediction['pred'] += test_prob / 5

        # 保存模型 & scaler
        os.makedirs('../user_data/model', exist_ok=True)
        torch.save(model.state_dict(), f'../user_data/model/mlp{fold_id}.pt')
        joblib.dump(scaler, f'../user_data/model/mlp_scaler{fold_id}.pkl')

    # ====== 离线评估部分 ======
    df_oof = pd.concat(oof)
    df_oof.sort_values(['user_id', 'pred'],
                       inplace=True,
                       ascending=[True, False])
    log.debug(f'df_oof.head: {df_oof.head()}')

    total = df_query[df_query['click_article_id'] != -1].user_id.nunique()
    #hitrate_5, mrr_5, hitrate_10, mrr_10, hitrate_20, mrr_20, hitrate_40, mrr_40, hitrate_50, mrr_50 = evaluate(df_oof, total)
    (hitrate_5, mrr_5,
        hitrate_10, mrr_10,
        hitrate_20, mrr_20,
        hitrate_40, mrr_40,
        hitrate_50, mrr_50,
        ndcg_5, map_5,
        ndcg_10, map_10,
        ndcg_20, map_20,
        ndcg_40, map_40,
        ndcg_50, map_50, auc_score) = evaluate(df_oof, total)

    #log.debug(f'eval metrics: {hitrate_5}, {mrr_5}, {hitrate_10}, {mrr_10}, {hitrate_20}, {mrr_20}, {hitrate_40}, {mrr_40}, {hitrate_50}, {mrr_50}')
    log.debug(f"Evaluation Metrics:\n"
          f"Hitrate at 5: {hitrate_5:.4f}, MRR at 5: {mrr_5:.4f}, "
          f"Hitrate at 10: {hitrate_10:.4f}, MRR at 10: {mrr_10:.4f}, "
          f"Hitrate at 20: {hitrate_20:.4f}, MRR at 20: {mrr_20:.4f}, "
          f"Hitrate at 40: {hitrate_40:.4f}, MRR at 40: {mrr_40:.4f}, "
          f"Hitrate at 50: {hitrate_50:.4f}, MRR at 50: {mrr_50:.4f}\n"
          
          f"NDCG at 5: {ndcg_5:.4f}, MAP at 5: {map_5:.4f}, "
          f"NDCG at 10: {ndcg_10:.4f}, MAP at 10: {map_10:.4f}, "
          f"NDCG at 20: {ndcg_20:.4f}, MAP at 20: {map_20:.4f}, "
          f"NDCG at 40: {ndcg_40:.4f}, MAP at 40: {map_40:.4f}, "
          f"NDCG at 50: {ndcg_50:.4f}, MAP at 50: {map_50:.4f},"
          f"AUC: {auc_score:.4f}")



# ===== 线上预测 =====
def online_predict(df_test):
    ycol = 'label'
    feature_names = list(
        filter(
            lambda x: x not in [ycol, 'created_at_datetime', 'click_datetime'],
            df_test.columns))
    feature_names.sort()

    prediction = df_test[['user_id', 'article_id']].copy()
    prediction['pred'] = 0.0

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f'Use device: {device}')

    X_all = df_test[feature_names].fillna(0).values.astype('float32')

    for fold_id in tqdm(range(5)):
        scaler = joblib.load(f'../user_data/model/mlp_scaler{fold_id}.pkl')
        X_scaled = scaler.transform(X_all)
        X_tensor = torch.from_numpy(X_scaled.astype('float32')).to(device)

        model = MLP(X_tensor.shape[1]).to(device)
        state_dict = torch.load(f'../user_data/model/mlp{fold_id}.pt',
                                map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        with torch.no_grad():
            logits = model(X_tensor)
            prob = torch.sigmoid(logits).cpu().numpy()
        prediction['pred'] += prob / 5

    # 生成提交文件
    df_sub = gen_sub(prediction)
    df_sub.sort_values(['user_id'], inplace=True)
    os.makedirs('../prediction_result', exist_ok=True)
    df_sub.to_csv(f'../prediction_result/result.csv', index=False)


if __name__ == '__main__':
    if mode == 'valid':
        df_feature = pd.read_pickle('../user_data/data/offline/feature.pkl')
        df_query = pd.read_pickle('../user_data/data/offline/query.pkl')

        # 仍然对 object 做 LabelEncoder（和 lgb 版本保持一致）
        for f in df_feature.select_dtypes('object').columns:
            lbl = LabelEncoder()
            df_feature[f] = lbl.fit_transform(df_feature[f].astype(str))

        train_model(df_feature, df_query)
    else:
        df_feature = pd.read_pickle('../user_data/data/online/feature.pkl')
        online_predict(df_feature)
