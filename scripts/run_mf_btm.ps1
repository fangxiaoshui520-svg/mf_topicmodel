param(
    [int]$NumTopics = 20
)

python -m src.topic_model.validate_btm_outputs --num-topics $NumTopics
python -m src.recommender.train --config configs/mf_btm.yaml
