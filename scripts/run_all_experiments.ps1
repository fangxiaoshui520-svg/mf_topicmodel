param(
    [int]$NumTopics = 20,
    [int]$TopicIterations = 200
)

python -m src.split_data --ratings-path data/processed/ratings.csv --output-dir data/processed
python -m src.topic_model.lda_model --num-topics $NumTopics --iterations $TopicIterations
python -m src.topic_model.btm_model --num-topics $NumTopics --iterations $TopicIterations
python -m src.recommender.train --config configs/mf.yaml
python -m src.recommender.train --config configs/mf_lda.yaml
python -m src.recommender.train --config configs/mf_btm.yaml
