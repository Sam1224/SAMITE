from huggingface_hub import snapshot_download

snapshot_download(repo_id='l-lt/LaSOT', repo_type='dataset', local_dir='./data/LaSOT')
snapshot_download(repo_id='l-lt/LaSOT-ext', repo_type='dataset', local_dir='./data/LaSOT-ext')
# snapshot_download(repo_id="SilvioGiancola/TrackingNet", 
#                   repo_type="dataset",
#                   revision="main",
#                   local_dir="./data/TrackingNet", 
#                   allow_patterns="*TEST/*")
