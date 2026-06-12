import os
import pandas as pd
import numpy as np

# =========================================
# DATASET FOLDER
# =========================================
dataset_folder = r"C:\Users\Edify\Desktop\youtube\dataset"

# =========================================
# STORE ALL DATAFRAMES
# =========================================
all_data = []

# =========================================
# READ ALL CSV FILES
# =========================================
for file in os.listdir(dataset_folder):

    if file.endswith("videos.csv"):

        file_path = os.path.join(dataset_folder, file)

        print(f"\nReading: {file}")

        # Try multiple encodings
        encodings = ['utf-8', 'latin1', 'ISO-8859-1']

        for enc in encodings:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                print(f"Loaded using {enc}")
                break
            except:
                continue

        # Add country column
        country = file[:2]
        df['country'] = country

        all_data.append(df)

# =========================================
# MERGE ALL DATASETS
# =========================================
final_df = pd.concat(all_data, ignore_index=True)

print("\nOriginal Dataset Shape:", final_df.shape)

# =========================================
# REMOVE DUPLICATES
# =========================================
final_df.drop_duplicates(inplace=True)

# =========================================
# REMOVE UNWANTED COLUMNS
# =========================================
remove_cols = [
    'thumbnail_link',
    'description',
    'ratings_disabled',
    'comments_disabled',
    'video_error_or_removed'
]

final_df.drop(columns=remove_cols, inplace=True)

# =========================================
# HANDLE MISSING VALUES
# =========================================
final_df.fillna(0, inplace=True)

# =========================================
# FEATURE ENGINEERING
# =========================================

# Engagement Rate
final_df['engagement_rate'] = (
    final_df['likes'] + final_df['comment_count']
) / (final_df['views'] + 1)

# Like Ratio
final_df['like_ratio'] = (
    final_df['likes']
) / (final_df['views'] + 1)

# Dislike Ratio
final_df['dislike_ratio'] = (
    final_df['dislikes']
) / (final_df['views'] + 1)

# Comment Ratio
final_df['comment_ratio'] = (
    final_df['comment_count']
) / (final_df['views'] + 1)

# Title Length
final_df['title_length'] = final_df['title'].astype(str).apply(len)

# Tags Count
final_df['tags_count'] = final_df['tags'].astype(str).apply(
    lambda x: len(str(x).split('|'))
)

# =========================================
# DATETIME FEATURES
# =========================================
final_df['publish_time'] = pd.to_datetime(
    final_df['publish_time'],
    errors='coerce'
)

final_df['publish_hour'] = final_df['publish_time'].dt.hour
final_df['publish_day'] = final_df['publish_time'].dt.day_name()

# =========================================
# REMOVE NULL DATETIME ROWS
# =========================================
final_df.dropna(inplace=True)

# =========================================
# CREATE TRENDING LABEL
# =========================================

# Sort by views descending
final_df = final_df.sort_values(by='views', ascending=False)

# Top 10,000 -> Trending
trending_df = final_df.head(10000).copy()
trending_df['is_trending'] = 1

# Bottom 10,000 -> Not Trending
not_trending_df = final_df.tail(10000).copy()
not_trending_df['is_trending'] = 0

# =========================================
# COMBINE BOTH
# =========================================
balanced_df = pd.concat(
    [trending_df, not_trending_df],
    ignore_index=True
)

# Shuffle dataset
balanced_df = balanced_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# =========================================
# FINAL DATASET INFO
# =========================================
print("\nFinal Balanced Dataset Shape:")
print(balanced_df.shape)

print("\nTarget Distribution:")
print(balanced_df['is_trending'].value_counts())

print("\nColumns:")
print(balanced_df.columns.tolist())

# =========================================
# SAVE FINAL DATASET
# =========================================
output_path = os.path.join(
    dataset_folder,
    "balanced_youtube_trending_dataset.csv"
)

balanced_df.to_csv(output_path, index=False)

# =========================================
# SUCCESS MESSAGE
# =========================================
print("\nFINAL BALANCED DATASET SAVED SUCCESSFULLY")
print(output_path)
