"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""
import os
import re
import unicodedata
from itertools import combinations
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy

def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    corpus = df.copy()

    def normalize_text(text):
        if pd.isna(text):
            return ""
        return unicodedata.normalize("NFC", str(text))
    
    corpus["processed_text"] = corpus["text"].apply(normalize_text)

    return corpus


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to language == 'en', process each text with nlp,
    #       collect entities into rows, return as a DataFrame
    english_df = df[df["language"] == "en"].copy()
    entity_rows = []

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        if pd.isna(text):
            continue

        doc = nlp(str(text))

        for ent in doc.ents:
            entity_rows.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })
    
    entity_df = pd.DataFrame(entity_rows, columns=[
        "text_id", "entity_text", "entity_label", "start_char", "end_char"
    ])

    return entity_df


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    if entity_df.empty:
        return {
            "top_entities": pd.DataFrame(columns=["entity_text", "entity_label", "count"]),
            "label_counts": {},
            "co_occurrence": pd.DataFrame(columns=["entity_a", "entity_b", "co_count"]),
            "per_category": pd.DataFrame(columns=["category", "entity_label", "count"])
        }
    
    top_entities = (entity_df
                    .groupby(["entity_text", "entity_label"])
                    .size()
                    .reset_index(name="count")
                    .sort_values("count", ascending=False)
                    .head(20)
    )

    label_counts = entity_df["entity_label"].value_counts().to_dict()

    pair_counter = Counter()
    for text_id, group in entity_df.groupby("text_id"):
        unique_entities = sorted(group["entity_text"].dropna().unique())

        for entity_a, entity_b in combinations(unique_entities, 2):
            pair_counter[(entity_a, entity_b)] += 1
    
    co_occurrence = pd.DataFrame([{"entity_a": pair[0], "entity_b":pair[1], "co_count": count}
                                for pair, count in pair_counter.items()]
    )

    if not co_occurrence.empty:
        co_occurrence = (co_occurrence.sort_values("co_count", ascending=False).head(50))
    else:
        co_occurrence = pd.DataFrame(columns=["entity_a", "entity_b", "co_count"])
    
    entity_with_category = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    per_category = (entity_with_category
                    .groupby(["category", "entity_label"])
                    .size()
                    .reset_index(name="count")
                    .sort_values(["category", "count"], ascending=[True, False])
    )

    stats = {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category
    }

    print("\n=== Entity Statistics Summary ===")
    print(f"Total extracted entities: {len(entity_df)}")
    print(f"Unique entities: {entity_df['entity_text'].nunique()}")
    print("\nTop 10 entities:")
    print(top_entities.head(10))
    print("\nTop co-occurring pairs:")
    print(co_occurrence.head(10))
    print("\nPer-category entity counts:")
    print(per_category.head(20))

    return stats




def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
    top_entities = stats["top_entities"].copy()

    if top_entities.empty:
        print("No entities to visualize.")
        return
    
    top_entities = top_entities.sort_values("count", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    for label in top_entities["entity_label"].unique():
        subset = top_entities[top_entities["entity_label"] == label]
        ax.barh(subset["entity_text"], subset["count"], label=label)
    
    ax.set_title("Top 20 Most Frequent Entities")
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Entity")
    ax.legend(title="Entity Type")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
    label_counts = stats["label_counts"]
    top_entities = stats["top_entities"].head(5)
    report = []
    report.append("Entity Analysis Report")
    report.append("=" * 30)

    report.append("\nEntity Counts by Type:")
    for label, count in label_counts.items():
        report.append(f"- {label}: {count}")
    
    report.append("\nTop 5 Most Frequent Entities:")
    for _, row in top_entities.iterrows():
        report.append(f"- {row['entity_text']} ({row['entity_label']}): {row['count']}")

    report.append("\nTop 3 Co-occurring Entity Pairs:")
    if co_occurrence is None or co_occurrence.empty:
        report.append("- No co-occurring pairs found.")
    else:
        for _, row in co_occurrence.head(3).iterrows():
            report.append(f"- {row['entity_a']} + {row['entity_b']}: {row['co_count']} texts")
    
    report.append("\nSummary:")
    report.append(
        "The entity analysis shows the most common organizations, locations, dates, "
        "people, and other named entities in the climate article corpus. The label "
        "counts show which types of entities dominate the dataset, while the top "
        "entities reveal the most repeated names or references. The co-occurrence "
        "pairs help show which entities are often discussed together in the same "
        "articles, which can reveal relationships between climate organizations, "
        "locations, events, and topics."
    )
    
    return "\n".join(report)

# Tier 1 functions go here
def normalize_date_entity(date_text):
    """
    Normalize DATE entity text into a standard year or year-month format.

    Examples:
    "2023" -> "2023"
    "March 2024" -> "2024-03"
    "20 March 2024" -> "2024-03"
    "2050" -> "2050"

    If no clear year is found, return None.
    """
    if pd.isna(date_text):
        return None
    
    text = str(date_text).strip()

    month_map = {
        "january": "01",
        "february": "02",
        "march": "03",
        "april": "04",
        "may": "05",
        "june": "06",
        "july": "07",
        "august": "08",
        "september": "09",
        "october": "10",
        "november": "11",
        "december": "12",
        "jan": "01",
        "feb": "02",
        "mar": "03",
        "apr": "04",
        "jun": "06",
        "jul": "07",
        "aug": "08",
        "sep": "09",
        "sept": "09",
        "oct": "10",
        "nov": "11",
        "dec": "12",
    }
    # Find a 4-digit year like 2023, 2030, 2050
    year_match = re.search(r"\b(19|20)\d{2}\b", text)
    if not year_match:
        return None
    
    year = year_match.group(0)

    # Try to find a month name
    lower_text = text.lower()
    for month_name, month_num in month_map.items():
        if re.search(rf"\b{month_name}\b", lower_text):
            return f"{year}-{month_num}"
    
    # If no month found, return just the year
    return year

def extract_temporal_entities(entity_df, articles_df):
    """
    Extract DATE entities and normalize them into year or year-month.

    Returns:
        DataFrame with text_id, normalized_date, category.
    """
    date_entities = entity_df[entity_df["entity_label"] == "DATE"].copy()

    if date_entities.empty:
        return pd.DataFrame(columns=["text_id", "entity_text", "normalized_date", "category"])
    
    date_entities["normalized_date"] = date_entities["entity_text"].apply(normalize_date_entity)

    # Keep only DATE entities that could be normalized
    date_entities = date_entities.dropna(subset=["normalized_date"])

    # Attach articale category
    temporal_df = date_entities.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    temporal_df = temporal_df[["text_id", "entity_text", "normalized_date", "category"]]

    return temporal_df

def analyze_entity_trends_over_time(entity_df, temporal_df):
    """
    Connect normalized DATE entities to other entities in the same article.
    
    This estimates which entities are mentioned around each year/year-month.
    """
    if temporal_df.empty or entity_df.empty:
        return pd.DataFrame(columns=["normalized_date", "entity_text", "entity_label", "count"])
    
    # Remove DATE entities from trend analysis because DATE is the timeline itself
    non_date_entities = entity_df[entity_df["entity_label"] != "DATE"].copy()

    # Join non-date entities with normalized dates from the same articale
    trend_df = non_date_entities.merge(
        temporal_df[["text_id", "normalized_date"]], on="text_id", how="inner"
    )

    trend_counts = (trend_df.groupby(
        ["normalized_date", "entity_text", "entity_label"]
    ).size().reset_index(name="count").sort_values(["normalized_date", "count"], ascending=[True, False]))

    return trend_counts

def visualize_temporal_trends(trend_counts, output_path="temporal_entity_trends.png"):
    """
    Create a line chart showing the frequency trends for top entities over time.
    """
    if trend_counts.empty:
        print("No temporal trends to visualize.")
        return
    
    # Use only year-level dates to keep the chart readable
    yearly_trends = trend_counts[trend_counts["normalized_date"].str.match(r"^\d{4}$", na=False)].copy()

    if yearly_trends.empty:
        print("No yearly temporal trends to visualize.")
        return
    
    # Focus on meaningful entity labels
    focus_labels = ["ORG", "GPE", "LOC", "PERSON", "PER"]
    yearly_trends = yearly_trends[yearly_trends["entity_label"].isin(focus_labels)]

    if yearly_trends.empty:
        print("No ORG/GPE/LOC/PERSON temporal trends to visualize.")
        return
    
    # Pick top 5 entities overall
    top_entities = (yearly_trends.groupby("entity_text")["count"].sum().sort_values(ascending=False).head(5).index.tolist())

    plot_df = yearly_trends[yearly_trends["entity_text"].isin(top_entities)]

    pivot_df = (plot_df.pivot_table(index="normalized_date", columns="entity_text", values="count", aggfunc="sum", fill_value=0).sort_index())

    fig, ax = plt.subplots(figsize=(10, 6))

    for entity in pivot_df.columns:
        ax.plot(pivot_df.index, pivot_df[entity], marker="o", label=entity)

    ax.set_title("Temporal Entity Trends by Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Entity Mentions")
    ax.legend(title="Entity")
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Temporal trend visualization saved to {output_path}")

def generate_temporal_analysis(temporal_df, trend_counts):
    """
    Generate a short paragraph explaining temporal entity patterns.
    """
    if temporal_df.empty or trend_counts.empty:
        return(
            "No clear temporal entity patterns were found because the pipeline could "
            "not normalize enough DATE entities into year or year-month format."
        )
    
    top_dates = (
        temporal_df["normalized_date"].value_counts().head(5).to_dict()
    )

    top_entities = (trend_counts.groupby(["entity_text", "entity_label"])["count"].sum().reset_index().sort_values("count", ascending=False).head(5))

    top_entities_text = ", ".join([
        f"{row['entity_text']} ({row['entity_label']}: {row['count']})"
        for _, row in top_entities.iterrows()
        ])
    top_dates_text = ", ".join([f"{date} ({count})" for date, count in top_dates.items()])

    analysis = (
        f"The temporal entity analysis shows that the most frequent normalized "
        f"time references were {top_dates_text}. These dates suggest that the "
        f"corpus often discusses climate topics through future targets, recent "
        f"reporting years, and long-term planning timelines. When non-date entities "
        f"were connected to these time references, the most frequent related entities "
        f"were {top_entities_text}. This suggests that climate coverage in the corpus "
        f"links time periods with major locations, organizations, and policy-related "
        f"actors. In particular, years such as 2030 and 2050 are useful signals for "
        f"tracking future climate targets, while recent years such as 2023 and 2024 "
        f"help show how current climate discussion is connected to organizations and "
        f"regions mentioned in the articles."
    )

    return analysis


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)

                    # Tier 1: Temporal Entity Analysis
                    print(f"\n{'='*50}")
                    print("Tier 1: Temporal Entity Analysis")

                    temporal_df = extract_temporal_entities(entities, corpus)
                    print(f"Normalized DATE entities: {len(temporal_df)}")

                    temporal_trends = analyze_entity_trends_over_time(
                        entities,
                        temporal_df
                    )

                    print("\nTop temporal trends:")
                    print(temporal_trends.head(20))

                    visualize_temporal_trends(
                        temporal_trends,
                        output_path="temporal_entity_trends.png"
                    )

                    temporal_analysis = generate_temporal_analysis(
                        temporal_df,
                        temporal_trends
                    )

                    with open("temporal_analysis.md", "w", encoding="utf-8") as f:
                        f.write("# Tier 1 Temporal Entity Analysis\n\n")
                        f.write(temporal_analysis)

                    temporal_df.to_csv("temporal_date_entities.csv", index=False)
                    temporal_trends.to_csv("temporal_entity_trends.csv", index=False)

                    print("\nTemporal analysis:")
                    print(temporal_analysis)
                    print("\nSaved temporal outputs:")
                    print("- temporal_date_entities.csv")
                    print("- temporal_entity_trends.csv")
                    print("- temporal_entity_trends.png")
                    print("- temporal_analysis.md")
