time=$(date "+%Y-%m-%d-%H:%M:%S")
# 处理数据
python data1.py --mode valid --logfile "${time}.log"

# itemcf 召回
python recall_itemcf.py --mode valid --logfile "${time}.log"

# binetwork 召回
python recall_binetwork.py --mode valid --logfile "${time}.log"

# w2v 召回
python recall_w2v.py --mode valid --logfile "${time}.log"

# 召回合并
python recall.py --mode valid --logfile "${time}.log"

# 排序特征
python rank_feature.py --mode valid --logfile "${time}.log"

# lgb 模型训练
python rank_lgb.py --mode valid --logfile "rank_lgb_auc.log"

# python rank_mlp.py --mode valid --logfile "${time}.log"

# python rank_mlp_listwise.py --mode valid --logfile "rank_mlp_listwise.log"

# python rank_cat.py --mode valid --logfile "${time}.log"