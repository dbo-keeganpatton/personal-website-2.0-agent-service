# Thrasher NLP Pipeline

Category: Data Science

Also called: Thrasher Sentiment Analysis

Web scraper and NLP pipeline that extracts interview Q&A from Thrasher Magazine, transforms the data through DBT, and scores each interview's sentiment with NLTK.

Technologies: Selenium, DBT, Airflow, Postgres, NLTK

## Purpose

Extracts Q&A text from interview articles on Thrashermagazine.com into a local Postgres database, then transforms it through two DBT models — removing punctuation and single-character tokens. The prepped data is tokenised and evaluated for sentiment using NLTK's SentimentIntensityAnalyzer, producing values from -1 to 1 aggregated per interview.

## Data Pipeline Structure

(Image: Data pipeline structure diagram)

## Tooling

- Pandas & Seaborn
- Postgres + SqlAlchemy
- Selenium + BeautifulSoup
- Apache Airflow
- DBT (Data Build Tool)
- NLTK

## Airflow DAG

(Image: Airflow DAG diagram)

## Sentiment Distribution

(Image: Histogram of Thrasher sentiment score distribution)
