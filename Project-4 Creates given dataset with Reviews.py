import pandas as pd
import numpy as np
import random

# Read the original dataset
df = pd.read_csv('Dataset for Data Analytics - Sheet1.csv')

# Define review templates based on product type and sentiment
positive_reviews = {
    'Monitor': [
        "Excellent monitor! The display quality is crystal clear and colors are vibrant.",
        "Great value for money. Perfect size for my workspace setup.",
        "Very satisfied with this purchase. Sharp image and easy to set up.",
        "Amazing monitor! The resolution is perfect for work and gaming.",
        "Highly recommend! Sleek design and excellent picture quality."
    ],
    'Phone': [
        "Love this phone! Fast performance and great camera quality.",
        "Best phone I've owned. Battery lasts all day and super responsive.",
        "Excellent purchase! The screen is beautiful and very smooth.",
        "Very happy with this phone. Great features for the price.",
        "Outstanding device! Fast, reliable, and looks premium."
    ],
    'Tablet': [
        "Perfect tablet for reading and browsing. Very lightweight and fast.",
        "Great for work and entertainment. Screen is gorgeous!",
        "Excellent tablet! Battery life is impressive and very portable.",
        "Love it! Perfect size and the display is stunning.",
        "Very satisfied. Great performance and easy to use."
    ],
    'Chair': [
        "Super comfortable chair! My back pain is gone after long work hours.",
        "Excellent ergonomic design. Very sturdy and well-built.",
        "Best office chair I've ever had. Worth every penny!",
        "Great quality and very comfortable for long sitting sessions.",
        "Highly recommend! Assembly was easy and it's very supportive."
    ],
    'Printer': [
        "Great printer! Fast printing and excellent quality.",
        "Very reliable and easy to set up. Prints beautifully!",
        "Excellent value! Works perfectly for home office needs.",
        "Love this printer! Quick, quiet, and produces sharp documents.",
        "Very satisfied with this purchase. Great features and performance."
    ],
    'Laptop': [
        "Amazing laptop! Super fast and perfect for my work needs.",
        "Excellent performance and battery life. Very happy with it!",
        "Best laptop in this price range. Sleek, fast, and reliable.",
        "Outstanding device! Handles everything I throw at it with ease.",
        "Very impressed! Great build quality and powerful performance."
    ],
    'Desk': [
        "Sturdy and spacious desk! Perfect for my home office setup.",
        "Great quality and easy to assemble. Very stable and functional.",
        "Love this desk! Plenty of space and looks professional.",
        "Excellent purchase! Solid construction and great value.",
        "Very happy with this desk. Perfect height and very durable."
    ]
}

negative_reviews = {
    'Monitor': [
        "Disappointed with the quality. Screen has dead pixels.",
        "Not worth the price. Display is dim and colors look washed out.",
        "Poor quality control. Arrived with scratches on the screen.",
        "Very unhappy. The stand is wobbly and build feels cheap.",
        "Regret this purchase. Multiple issues with connectivity."
    ],
    'Phone': [
        "Battery drains too fast. Very disappointing performance.",
        "Camera quality is poor. Not as advertised.",
        "Frequent freezing and lagging. Very frustrating to use.",
        "Build quality is terrible. Feels cheap and flimsy.",
        "Not worth it. Many bugs and poor customer support."
    ],
    'Tablet': [
        "Very slow and laggy. Apps crash frequently.",
        "Battery life is terrible. Dies within a few hours.",
        "Screen is not responsive. Very frustrating experience.",
        "Poor quality for the price. Expected much better.",
        "Disappointed. Storage fills up too quickly."
    ],
    'Chair': [
        "Uncomfortable and poor lumbar support. Back hurts after sitting.",
        "Broke after just 2 months. Very poor quality.",
        "Assembly was a nightmare. Instructions unclear and parts missing.",
        "Not ergonomic at all. Caused more back pain.",
        "Cheap materials. Cushion flattened within weeks."
    ],
    'Printer': [
        "Constant paper jams. Very unreliable.",
        "Ink runs out too quickly. Expensive to maintain.",
        "Print quality is poor. Text is blurry and smudged.",
        "Difficult to set up. WiFi connection keeps dropping.",
        "Very slow printing. Not worth the money."
    ],
    'Laptop': [
        "Overheats constantly. Shuts down randomly.",
        "Battery life is terrible. Lasts only 2 hours.",
        "Very slow performance. Freezes frequently.",
        "Keyboard stopped working after a month. Poor quality.",
        "Screen flickers and has dead pixels. Very disappointed."
    ],
    'Desk': [
        "Wobbly and unstable. Not safe for heavy equipment.",
        "Poor quality materials. Scratched easily.",
        "Assembly was terrible. Missing screws and unclear instructions.",
        "Too small for the price. Very disappointed.",
        "Surface started peeling after a few weeks. Cheap quality."
    ]
}

neutral_reviews = {
    'Monitor': [
        "It's okay. Does the job but nothing special.",
        "Average monitor. Works fine for basic tasks.",
        "Decent for the price. Not amazing but acceptable.",
        "It's fine. Gets the job done for everyday use.",
        "Mediocre quality. Expected a bit more."
    ],
    'Phone': [
        "It's alright. Works but has some minor issues.",
        "Average phone. Nothing exceptional but functional.",
        "Decent for basic use. Camera could be better.",
        "It's okay. Battery life is just average.",
        "Mediocre performance. Gets the job done."
    ],
    'Tablet': [
        "It's fine for basic browsing. Nothing more.",
        "Average tablet. Speed could be better.",
        "Decent but not impressive. Does what it should.",
        "It's okay. Screen quality is just average.",
        "Mediocre. Works but has limitations."
    ],
    'Chair': [
        "It's comfortable enough for short periods.",
        "Average chair. Okay for the price.",
        "Decent but not exceptional. Does the job.",
        "It's fine. Could use better padding.",
        "Mediocre quality. Acceptable for occasional use."
    ],
    'Printer': [
        "It works. Print quality is acceptable.",
        "Average printer. Gets the job done slowly.",
        "Decent for occasional use. Nothing special.",
        "It's okay. Setup was somewhat difficult.",
        "Mediocre. Works but has quirks."
    ],
    'Laptop': [
        "It's functional. Performance is just okay.",
        "Average laptop. Battery life could be better.",
        "Decent for basic tasks. Not for heavy use.",
        "It's fine. Speed is acceptable for the price.",
        "Mediocre. Works but has some lag."
    ],
    'Desk': [
        "It's stable enough. Does what it should.",
        "Average desk. Assembly took some time.",
        "Decent size. Quality is acceptable.",
        "It's okay. Looks fine in my office.",
        "Mediocre. Functional but not impressive."
    ]
}

def generate_review(product, order_status):
    """Generate a review based on product type and order status"""
    # Cancelled and Returned orders typically get negative reviews
    if order_status in ['Cancelled', 'Returned']:
        review_type = 'negative'
        sentiment = 'Negative'
        rating = random.randint(1, 3)
    # Delivered orders can have mixed reviews
    elif order_status == 'Delivered':
        rand = random.random()
        if rand < 0.6:  # 60% positive
            review_type = 'positive'
            sentiment = 'Positive'
            rating = random.randint(4, 5)
        elif rand < 0.85:  # 25% neutral
            review_type = 'neutral'
            sentiment = 'Neutral'
            rating = 3
        else:  # 15% negative
            review_type = 'negative'
            sentiment = 'Negative'
            rating = random.randint(1, 3)
    else:  # Shipped or Pending - mostly positive or neutral
        rand = random.random()
        if rand < 0.7:
            review_type = 'positive'
            sentiment = 'Positive'
            rating = random.randint(4, 5)
        else:
            review_type = 'neutral'
            sentiment = 'Neutral'
            rating = 3
    
    # Select review based on type
    if review_type == 'positive':
        review = random.choice(positive_reviews[product])
    elif review_type == 'negative':
        review = random.choice(negative_reviews[product])
    else:
        review = random.choice(neutral_reviews[product])
    
    return review, sentiment, rating

# Generate reviews for each row
reviews = []
sentiments = []
ratings = []

for idx, row in df.iterrows():
    product = row['Product']
    status = row['OrderStatus']
    review, sentiment, rating = generate_review(product, status)
    reviews.append(review)
    sentiments.append(sentiment)
    ratings.append(rating)

# Add new columns to dataframe
df['Review'] = reviews
df['Sentiment'] = sentiments
df['Rating'] = ratings

# Save to CSV
df.to_csv('Dataset_with_Reviews.csv', index=False)

print("Dataset created successfully!")
print(f"Total records: {len(df)}")
print(f"\nSentiment Distribution:")
print(df['Sentiment'].value_counts())
print(f"\nSample reviews:")
print(df[['Product', 'Review', 'Sentiment', 'Rating']].head(10))