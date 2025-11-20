import argparse
import gc
import os
import random
import warnings

import joblib
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from catboost import CatBoostClassifier, Pool

from utils import Logger, evaluate, gen_sub

warnings.filterwarnings('ignore')

seed = 2020
random.seed(seed)

# 命令行参数
parser = argparse.ArgumentParser(description='catboost 排序')
parser.add_argument('--mode', default='valid')
parser.add_argument('--logfile', default='catboost_rank.log')

args = parser.parse_args()

mode = args.mode
logfile = args.logfile

# 初始化日志
os.makedirs('../user_data/log', exist_ok=True)
log = Logger(f'../user_data/log/{logfile}').logger
log.info(f'catboost 排序，mode: {mode}')


def train_model(df_feature, df_query):
    df_train = df_feature[df_feature['label'].notnull()]
    df_test = df_feature[df_feature['label'].isnull()]

    # 是否有无标签样本（线上预测用），离线调试时基本是 False
    has_test = len(df_test) > 0

    ycol = 'label'
    feature_names = list(
        filter(
            lambda x: x not in [ycol, 'created_at_datetime', 'click_datetime'],
            df_train.columns))
    feature_names.sort()

    oof = []
    df_importance_list = []

    # 如果之后想顺便预测 test，再用到 prediction
    if has_test:
        prediction = df_test[['user_id', 'article_id']].copy()
        prediction['pred'] = 0.0
    else:
        prediction = None

    # 5 折 GroupKFold
    kfold = GroupKFold(n_splits=5)
    for fold_id, (trn_idx, val_idx) in enumerate(
            kfold.split(df_train[feature_names], df_train[ycol], df_train['user_id'])):

        X_train = df_train.iloc[trn_idx][feature_names]
        Y_train = df_train.iloc[trn_idx][ycol]

        X_val = df_train.iloc[val_idx][feature_names]
        Y_val = df_train.iloc[val_idx][ycol]

        log.debug(
            f'\nFold_{fold_id + 1} Training ================================\n'
        )

        # 每一折单独初始化一个 CatBoost 模型
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",
            depth=8,
            learning_rate=0.05,
            iterations=10000,
            random_seed=seed,
            od_type="Iter",      # 类似 early stopping
            od_wait=100,
            verbose=False        # 具体 log 用我们自己的 logger 控制
        )

        train_pool = Pool(X_train, label=Y_train)
        val_pool = Pool(X_val, label=Y_val)

        model.fit(
            train_pool,
            eval_set=val_pool,
            use_best_model=True,
            verbose=50
        )

        # 验证集预测（离线评估用）
        pred_val = model.predict_proba(val_pool)[:, 1]

        df_oof = df_train.iloc[val_idx][['user_id', 'article_id', ycol]].copy()
        df_oof['pred'] = pred_val
        oof.append(df_oof)

        # 如果确实有 test，再预测 test
        if has_test:
            X_test = df_test[feature_names]
            if len(X_test) > 0:
                test_pool = Pool(X_test)
                pred_test = model.predict_proba(test_pool)[:, 1]
                prediction['pred'] += pred_test / 5

        # 保存这一折的特征重要性
        df_importance = pd.DataFrame({
            'feature_name': feature_names,
            'importance': model.get_feature_importance(),
        })
        df_importance_list.append(df_importance)

        # 保存每一折的 catboost 模型
        joblib.dump(model, f'../user_data/model/catboost{fold_id}.pkl')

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

    log.debug(
        f'hit@5={hitrate_5:.4f}, mrr@5={mrr_5:.4f}, ndcg@5={ndcg_5:.4f}, map@5={map_5:.4f}, '
        f'hit@10={hitrate_10:.4f}, mrr@10={mrr_10:.4f}, ndcg@10={ndcg_10:.4f}, map@10={map_10:.4f}, '
        f'hit@20={hitrate_20:.4f}, mrr@20={mrr_20:.4f}, ndcg@20={ndcg_20:.4f}, map@20={map_20:.4f}, '
        f'hit@40={hitrate_40:.4f}, mrr@40={mrr_40:.4f}, ndcg@40={ndcg_40:.4f}, map@40={map_40:.4f}, '
        f'hit@50={hitrate_50:.4f}, mrr@50={mrr_50:.4f}, ndcg@50={ndcg_50:.4f}, map@50={map_50:.4f}'
        f', AUC={auc_score:.4f}'
    )

    # 如果这次确实有 test，就顺带生成一份提交
    if has_test and prediction is not None:
        df_sub = gen_sub(prediction)
        df_sub.sort_values(['user_id'], inplace=True)
        os.makedirs('../prediction_result', exist_ok=True)
        df_sub.to_csv(f'../prediction_result/result.csv', index=False)


def online_predict(df_test):
    ycol = 'label'
    feature_names = list(
        filter(
            lambda x: x not in [ycol, 'created_at_datetime', 'click_datetime'],
            df_test.columns))
    feature_names.sort()

    prediction = df_test[['user_id', 'article_id']].copy()
    prediction['pred'] = 0.0

    for fold_id in tqdm(range(5)):
        model = joblib.load(f'../user_data/model/catboost{fold_id}.pkl')
        test_pool = Pool(df_test[feature_names])
        pred_test = model.predict_proba(test_pool)[:, 1]
        prediction['pred'] += pred_test / 5

    # 生成提交文件
    df_sub = gen_sub(prediction)
    df_sub.sort_values(['user_id'], inplace=True)
    os.makedirs('../prediction_result', exist_ok=True)
    df_sub.to_csv(f'../prediction_result/result.csv', index=False)


if __name__ == '__main__':
    if mode == 'valid':
        df_feature = pd.read_pickle('../user_data/data/offline/feature.pkl')
        df_query = pd.read_pickle('../user_data/data/offline/query.pkl')

        # 和 LightGBM 版本保持一致，对 object 做 LabelEncode
        for f in df_feature.select_dtypes('object').columns:
            lbl = LabelEncoder()
            df_feature[f] = lbl.fit_transform(df_feature[f].astype(str))

        train_model(df_feature, df_query)
    else:
        df_feature = pd.read_pickle('../user_data/data/online/feature.pkl')
        # 这里如果有 object 特征，实际也需要做同样的编码，这里先保持和原脚本一致
        online_predict(df_feature)
