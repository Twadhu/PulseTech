# P9 experiment framework

ExperimentConfig declares experiment ID, dataset, equipment, seed, model,
hyperparameters, feature configuration and split manifest. SQLite stores
created/completed/failed status and result JSON. P9 baselines use first-half
training and second-half test. A repeatable run exports JSON and Markdown.
