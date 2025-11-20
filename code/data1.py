# 数据准备

import argparse
import os
import random
from random import sample

import pandas as pd
from tqdm import tqdm

from utils import Logger

random.seed(2020)

# 命令行参数
parser = argparse.ArgumentParser(description='数据处理')
parser.add_argument('--mode', default='valid')
parser.add_argument('--logfile', default='test.log')

args = parser.parse_args()

mode = args.mode
logfile = args.logfile

# 初始化日志
os.makedirs('../user_data/log', exist_ok=True)
log = Logger(f'../user_data/log/{logfile}').logger
log.info(f'数据处理，mode: {mode}')


def data_offline(df_train_click, df_test_click):
    """
    简化且稳妥的 offline 数据划分：
    - 从训练用户中随机抽一部分作为验证用户
    - 验证用户：最后一条点击 -> valid_query，其余 -> click
    - 其他用户：所有点击 -> click
    - 再把 testB 的用户加到 query 里，click_article_id = -1
    """
    log.info("Start data_offline (simplified version)")

    # 先按时间排序，确保“最后一条”真的是最后一次点击
    df_train_click = df_train_click.sort_values(
        ['user_id', 'click_timestamp']
    ).reset_index(drop=True)

    # 所有训练用户的去重列表
    train_users_unique = df_train_click['user_id'].unique().tolist()
    # 想抽多少个验证用户：最多 50,000，实际不超过总用户数
    n_val = min(50000, len(train_users_unique))

    # 从训练用户里采样验证用户
    val_users = set(random.sample(train_users_unique, n_val))
    log.debug(f'val_users num: {len(val_users)}')

    click_list = []
    valid_query_list = []

    # 按 user_id 分组，逐个用户处理
    for user_id, g in tqdm(df_train_click.groupby('user_id')):
        # 这个用户的点击序列
        g = g.sort_values('click_timestamp')

        if user_id in val_users:
            # 验证用户：至少要有一条点击
            if len(g) >= 1:
                # 最后一条作为 query
                last = g.iloc[-1:]
                valid_query_list.append(
                    last[['user_id', 'click_article_id']]
                )
                # 前面的作为训练 click（如果只有一条，就没有历史）
                if len(g) > 1:
                    click_list.append(g.iloc[:-1])
            else:
                # 理论上不会到这，但防守性写法：全放 click
                click_list.append(g)
        else:
            # 非验证用户：所有点击都当训练历史
            click_list.append(g)

    # 拼接 click 表
    if len(click_list) > 0:
        df_click = pd.concat(click_list, sort=False).reset_index(drop=True)
    else:
        # 极端情况防守性处理：直接用原始训练 click
        log.warning("click_list 为空，直接使用原始 df_train_click 作为 click")
        df_click = df_train_click.copy().reset_index(drop=True)

    # 拼接 valid_query 表
    if len(valid_query_list) > 0:
        df_valid_query = pd.concat(valid_query_list,
                                   sort=False).reset_index(drop=True)
    else:
        # 如果一个验证样本都没生成，给个提醒并创建空表
        log.warning("valid_query_list 为空，df_valid_query 将是空表")
        df_valid_query = pd.DataFrame(columns=['user_id', 'click_article_id'])

        # ========= 这里开始替换原来的 “testB 用户加到 query”的部分 =========

    # 先只用训练数据构造离线验证 query
    df_query = df_valid_query.copy()

    # 尝试把 test 的用户也加进来（可选）
    if 'user_id' in df_test_click.columns:
        log.info("df_test_click 中存在 user_id 列，尝试将 test 用户也加入 offline query（click_article_id = -1）")
        test_users = df_test_click['user_id'].unique()
        test_query_list = [[u, -1] for u in test_users]
        df_test_query = pd.DataFrame(
            test_query_list,
            columns=['user_id', 'click_article_id']
        )
        df_query = pd.concat([df_query, df_test_query],
                             sort=False).reset_index(drop=True)
    else:
        log.warning("df_test_click 中没有 user_id 列，offline 模式只使用训练用户构造 df_query")

    log.debug(
        f'df_query shape: {df_query.shape}, df_click shape: {df_click.shape}'
    )
    log.debug(f'{df_query.head()}')
    log.debug(f'{df_click.head()}')

    # 保存文件
    os.makedirs('../user_data/data/offline', exist_ok=True)
    df_click.to_pickle('../user_data/data/offline/click.pkl')
    df_query.to_pickle('../user_data/data/offline/query.pkl')
    # ========= 替换结束 =========



def data_online(df_train_click, df_test_click):
    test_users = df_test_click['user_id'].unique()
    test_query_list = []

    for user in tqdm(test_users):
        test_query_list.append([user, -1])

    df_test_query = pd.DataFrame(test_query_list,
                                 columns=['user_id', 'click_article_id'])

    df_query = df_test_query
    df_click = pd.concat([df_train_click, df_test_click],
                         sort=False).reset_index(drop=True)
    df_click = df_click.sort_values(['user_id',
                                     'click_timestamp']).reset_index(drop=True)

    log.debug(
        f'df_query shape: {df_query.shape}, df_click shape: {df_click.shape}')
    log.debug(f'{df_query.head()}')
    log.debug(f'{df_click.head()}')

    # 保存文件
    os.makedirs('../data/online', exist_ok=True)

    df_click.to_pickle('../user_data/data/online/click.pkl')
    df_query.to_pickle('../user_data/data/online/query.pkl')


if __name__ == '__main__':
    df_train_click = pd.read_csv('../tcdata/train_click_log.csv')
    df_test_click = pd.read_csv('../tcdata/testA_click_log.csv')

    log.debug(
        f'df_train_click shape: {df_train_click.shape}, df_test_click shape: {df_test_click.shape}'
    )

    if mode == 'valid':
        data_offline(df_train_click, df_test_click)
    else:
        data_online(df_train_click, df_test_click)
