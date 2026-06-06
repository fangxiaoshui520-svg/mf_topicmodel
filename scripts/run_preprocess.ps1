param(
    [string]$RawPath = "data/raw/reviews.json",
    [string]$OutputDir = "data/processed"
)

python src/preprocess.py --raw-path $RawPath --output-dir $OutputDir
python src/split_data.py --ratings-path "$OutputDir/ratings.csv" --output-dir $OutputDir
