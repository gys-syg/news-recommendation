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


# ===== MLP 模型定义 =====
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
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
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_state = None
    patience = 3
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
        val_auc = roc_auc_score(y_val, val_preds)
        log.debug(
            f'Fold {fold_id + 1}, epoch {epoch}, '
            f'train_loss={train_loss:.4f}, val_auc={val_auc:.6f}'
        )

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


# ===== 训练 + 线下验证 =====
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

        # 简单做个“特征重要性”：第一层权重的平均绝对值
        with torch.no_grad():
            first_layer = model.net[0]  # nn.Linear
            weight_importance = first_layer.weight.abs().mean(dim=0).cpu().numpy()
        df_imp = pd.DataFrame({
            'feature_name': feature_names,
            'importance': weight_importance,
        })
        df_importance_list.append(df_imp)

        # 保存模型 & scaler
        os.makedirs('../user_data/model', exist_ok=True)
        torch.save(model.state_dict(), f'../user_data/model/mlp{fold_id}.pt')
        joblib.dump(scaler, f'../user_data/model/mlp_scaler{fold_id}.pkl')

    # ====== 离线评估部分 ======
    df_importance = pd.concat(df_importance_list)
    df_importance = df_importance.groupby('feature_name')['importance'] \
                                 .mean().sort_values(ascending=False).reset_index()
    log.debug(f'importance: {df_importance}')

    df_oof = pd.concat(oof)
    df_oof.sort_values(['user_id', 'pred'],
                       inplace=True,
                       ascending=[True, False])
    log.debug(f'df_oof.head: {df_oof.head()}')

    total = df_query[df_query['click_article_id'] != -1].user_id.nunique()
    metrics = evaluate(df_oof, total)  # 不管你 evaluate 返回多少个指标，直接 log 出来
    log.debug(f'eval metrics: {metrics}')

    # 如果这次确实有 test，就顺带生成一份提交
    if has_test and prediction is not None:
        df_sub = gen_sub(prediction)
        df_sub.sort_values(['user_id'], inplace=True)
        os.makedirs('../prediction_result', exist_ok=True)
        df_sub.to_csv(f'../prediction_result/result.csv', index=False)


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
