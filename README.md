# YouTube Comment Sentiment Analysis

Collects the comments on a YouTube video, cleans them, labels their sentiment, and trains a
classifier that predicts the sentiment of new comments. A small Flask page takes a video link and
a comment and returns the prediction.

## Pipeline

1. **Collect:** fetch a video's comments with the YouTube Data API v3 (100 per request, paginated).
   The sample run collected 515 comments from one video.
2. **Clean:** remove links, digits and special characters; lowercase; remove stopwords; lemmatize (NLTK WordNet).
3. **Explore:** word cloud and comment-length histogram.
4. **Label:** score each comment with NLTK's VADER and turn the compound score into a label.
5. **Classify:** TF-IDF features (top 100 terms) and Multinomial Naive Bayes, with an 80/20 train/test split.
6. **Serve:** a Flask page that takes a video link and a new comment and shows the predicted sentiment.

## Results (sample run)

| | |
|---|---|
| Comments | 515 (350 labelled negative, 165 positive) |
| Test accuracy | 0.80 on 103 held-out comments |
| Positive class | precision 0.88, recall 0.44 |

## What I'd do differently

- **Labels:** the labels come from VADER, not human annotation, so the accuracy measures agreement
  with VADER rather than true sentiment. A hand-labelled sample would give a real test set.
- **Neutral comments:** the threshold sends comments with a score of 0 (e.g. "anyone know song?") to
  *negative*. A three-class setup (positive, neutral, negative) with VADER's usual ±0.05 cut-offs fits the data better.
- **Scale:** one video and 100 features is small. More videos and a transformer baseline would show
  whether the simple model holds up.

## Running it

```bash
pip install google-api-python-client pandas nltk scikit-learn wordcloud matplotlib flask
```

Open the notebook and replace `YOUR_YOUTUBE_API_KEY` with your own key
([how to get one](https://developers.google.com/youtube/v3/getting-started)). Keep keys out of
version control. The Flask cell expects `index.html` and `result.html` templates, which are not
included in this repository.
