param(
    [int]$NumTopics = 20,
    [int]$Iterations = 200
)

python -m src.topic_model.lda_model --num-topics $NumTopics --iterations $Iterations
python -m src.topic_model.btm_model --num-topics $NumTopics --iterations $Iterations
