import argparse
import math
import os
import pickle
import random
import signal
from collections import defaultdict
from random import shuffle

import multitasking
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import Logger, evaluate

max_threads = multitasking.config['CPU_CORES']
multitasking.set_max_threads(max_threads)
multitasking.set_engine('process')
signal.signal(signal.SIGINT, multitasking.killall)

random.seed(2020)

# 命令行参数
parser = argparse.ArgumentParser(description='itemcf 召回')
parser.add_argument('--mode', default='valid') # 'valid' 线下验证；否则线上
parser.add_argument('--logfile', default='test.log')

args = parser.parse_args()

mode = args.mode
logfile = args.logfile

# 初始化日志
os.makedirs('../user_data/log', exist_ok=True)
log = Logger(f'../user_data/log/{logfile}').logger
log.info(f'itemcf 召回，mode: {mode}')

# 计算两两物品间相似度，输出相似度矩阵（字典表示）
def cal_sim(df):
    # 得到用户-物品交互字典
    user_item_ = df.groupby('user_id')['click_article_id'].agg(
        lambda x: list(x)).reset_index()
    user_item_dict = dict(
        zip(user_item_['user_id'], user_item_['click_article_id']))

    item_cnt = defaultdict(int) # 统计物品点击次数
    sim_dict = {} # 初始化物品相似度矩阵（字典表示）

    for _, items in tqdm(user_item_dict.items()):
        for loc1, item in enumerate(items):
            item_cnt[item] += 1
            sim_dict.setdefault(item, {})

            for loc2, relate_item in enumerate(items):
                if item == relate_item: # 不计算和自己的相似度
                    continue

                sim_dict[item].setdefault(relate_item, 0)

                # 位置信息权重
                # 考虑文章的正向顺序点击和反向顺序点击
                loc_alpha = 1.0 if loc2 > loc1 else 0.7
                loc_weight = loc_alpha * (0.9**(np.abs(loc2 - loc1) - 1)) # 离得越近权重越高

                sim_dict[item][relate_item] += loc_weight  / \
                    math.log(1 + len(items)) # 用户交互过的物品越多，贡献越低

    # 做归一化
    for item, relate_items in tqdm(sim_dict.items()):
        for relate_item, cij in relate_items.items():
            sim_dict[item][relate_item] = cij / \
                math.sqrt(item_cnt[item] * item_cnt[relate_item])

    return sim_dict, user_item_dict # 返回物品相似度矩阵（字典）和用户-物品交互字典


@multitasking.task
def recall(df_query, item_sim, user_item_dict, worker_id):
    data_list = []

    for user_id, item_id in tqdm(df_query.values):
        rank = {}

        if user_id not in user_item_dict:
            continue
        
        # 找出用户最近点过的几篇文章
        interacted_items = user_item_dict[user_id]
        interacted_items = interacted_items[::-1][:2] # 只取最近两篇（[::-1] 是反转）

        for loc, item in enumerate(interacted_items):
            for relate_item, wij in sorted(item_sim[item].items(),
                                           key=lambda d: d[1],
                                           reverse=True)[0:200]: # 从 item_sim 中取这篇文章的前200个最相似文章
                if relate_item not in interacted_items: # 不推荐用户已经点过的文章
                    rank.setdefault(relate_item, 0)
                    rank[relate_item] += wij * (0.7**loc) # 考虑位置权重，最近点击的文章权重更高
                    # 如果被多篇文章推荐到，则累加相似度得分

        sim_items = sorted(rank.items(), key=lambda d: d[1],
                           reverse=True)[:100] # 取前100篇作为最终推荐结果
        item_ids = [item[0] for item in sim_items]
        item_sim_scores = [item[1] for item in sim_items]

        df_temp = pd.DataFrame()
        df_temp['article_id'] = item_ids
        df_temp['sim_score'] = item_sim_scores
        df_temp['user_id'] = user_id

        if item_id == -1: # 给打上是否真实点击的标签
            df_temp['label'] = np.nan
        else:
            df_temp['label'] = 0
            df_temp.loc[df_temp['article_id'] == item_id, 'label'] = 1

        df_temp = df_temp[['user_id', 'article_id', 'sim_score', 'label']]
        df_temp['user_id'] = df_temp['user_id'].astype('int')
        df_temp['article_id'] = df_temp['article_id'].astype('int')

        data_list.append(df_temp)

    df_data = pd.concat(data_list, sort=False)

    os.makedirs('../user_data/tmp/itemcf', exist_ok=True)
    df_data.to_pickle(f'../user_data/tmp/itemcf/{worker_id}.pkl')


if __name__ == '__main__':
    # 如果是valid线下验证，加载线下数据；否则加载线上数据
    if mode == 'valid':
        df_click = pd.read_pickle('../user_data/data/offline/click.pkl')
        df_query = pd.read_pickle('../user_data/data/offline/query.pkl')

        os.makedirs('../user_data/sim/offline', exist_ok=True)
        sim_pkl_file = '../user_data/sim/offline/itemcf_sim.pkl'
    else:
        df_click = pd.read_pickle('../user_data/data/online/click.pkl')
        df_query = pd.read_pickle('../user_data/data/online/query.pkl')

        os.makedirs('../user_data/sim/online', exist_ok=True)
        sim_pkl_file = '../user_data/sim/online/itemcf_sim.pkl'

    log.debug(f'df_click shape: {df_click.shape}')
    log.debug(f'{df_click.head()}')

    # 计算物品相似度矩阵和用户-点击物品字典，并保存
    item_sim, user_item_dict = cal_sim(df_click)
    f = open(sim_pkl_file, 'wb')
    pickle.dump(item_sim, f)
    f.close()

    # 召回
    n_split = max_threads
    all_users = df_query['user_id'].unique()
    shuffle(all_users) # 随机打乱用户顺序，防止“某一段ID的用户都很难/很简单”，导致有的进程特别慢，有的特别快。打乱能让任务更均匀
    total = len(all_users)
    n_len = total // n_split

    # 清空临时文件夹
    for path, _, file_list in os.walk('../user_data/tmp/itemcf'):
        for file_name in file_list:
            os.remove(os.path.join(path, file_name))

    for i in range(0, total, n_len): # 并行计算recall
        part_users = all_users[i:i + n_len]
        df_temp = df_query[df_query['user_id'].isin(part_users)]
        recall(df_temp, item_sim, user_item_dict, i)

    multitasking.wait_for_tasks() # 等待并行计算
    log.info('合并任务')

    df_data = pd.DataFrame()
    for path, _, file_list in os.walk('../user_data/tmp/itemcf'):
        for file_name in file_list:
            df_temp = pd.read_pickle(os.path.join(path, file_name))
            # df_data = df_data.append(df_temp)
            df_data = pd.concat([df_data, df_temp], ignore_index=True)

    # 必须加，对其进行排序
    df_data = df_data.sort_values(['user_id', 'sim_score'],
                                  ascending=[True,
                                             False]).reset_index(drop=True)
    log.debug(f'df_data.head: {df_data.head()}')

    # 计算召回指标
    if mode == 'valid':
        log.info(f'计算召回指标')

        total = df_query[df_query['click_article_id'] != -1].user_id.nunique()

        '''hitrate_5, mrr_5, hitrate_10, mrr_10, hitrate_20, mrr_20, hitrate_40, mrr_40, hitrate_50, mrr_50 = evaluate(
            df_data[df_data['label'].notnull()], total)'''
        
        (hitrate_5, mrr_5,
        hitrate_10, mrr_10,
        hitrate_20, mrr_20,
        hitrate_40, mrr_40,
        hitrate_50, mrr_50,
        ndcg_5, map_5,
        ndcg_10, map_10,
        ndcg_20, map_20,
        ndcg_40, map_40,
        ndcg_50, map_50) = evaluate(
            df_data[df_data['label'].notnull()], total)


        '''log.debug(
            f'itemcf: {hitrate_5}, {mrr_5}, {hitrate_10}, {mrr_10}, {hitrate_20}, {mrr_20}, {hitrate_40}, {mrr_40}, {hitrate_50}, {mrr_50}'
        )'''

        log.debug(
            f'itemcf: hit5={hitrate_5}, mrr5={mrr_5}, '
            f'hit10={hitrate_10}, mrr10={mrr_10}, '
            f'hit20={hitrate_20}, mrr20={mrr_20}, '
            f'hit40={hitrate_40}, mrr40={mrr_40}, '
            f'hit50={hitrate_50}, mrr50={mrr_50}, '
            f'ndcg5={ndcg_5}, map5={map_5}, '
            f'ndcg10={ndcg_10}, map10={map_10}, '
            f'ndcg20={ndcg_20}, map20={map_20}, '
            f'ndcg40={ndcg_40}, map40={map_40}, '
            f'ndcg50={ndcg_50}, map50={map_50}'
        )

    # 保存召回结果
    if mode == 'valid':
        df_data.to_pickle('../user_data/data/offline/recall_itemcf.pkl')
    else:
        df_data.to_pickle('../user_data/data/online/recall_itemcf.pkl')
