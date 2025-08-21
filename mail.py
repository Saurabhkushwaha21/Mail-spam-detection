import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from scipy.sparse import hstack

# Load dataset
mail_data = pd.read_csv(r"C:\Users\kushw\Downloads\mail_data.csv",encoding='latin1')
mail_data = mail_data.where(pd.notnull(mail_data), '')

# Encode labels
mail_data.loc[mail_data['Category'] == 'spam', 'Category'] = 0
mail_data.loc[mail_data['Category'] == 'ham', 'Category'] = 1
mail_data['Category'] = mail_data['Category'].astype(int)

# Add custom features
mail_data['message_length'] = mail_data['Message'].apply(len)
mail_data['digit_count'] = mail_data['Message'].apply(lambda x: len(re.findall(r'\d', x)))
mail_data['special_char_count'] = mail_data['Message'].apply(lambda x: len(re.findall(r'[^a-zA-Z0-9\s]', x)))
mail_data['uppercase_word_count'] = mail_data['Message'].apply(lambda x: sum(1 for word in x.split() if word.isupper()))

# Split data
X = mail_data[['Message', 'message_length', 'digit_count', 'special_char_count', 'uppercase_word_count']]
y = mail_data['Category']

# TF-IDF only on message text
tfidf = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
X_tfidf = tfidf.fit_transform(X['Message'])

# Combine with numerical features
numerical_features = X[['message_length', 'digit_count', 'special_char_count', 'uppercase_word_count']].values
X_combined = hstack([X_tfidf, numerical_features])

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=3)
# Train model
model = LogisticRegression()
model.fit(x_train, y_train)

# Accuracy
train_pred = model.predict(x_train)
test_pred = model.predict(x_test)
print("Training Accuracy:", accuracy_score(y_train, train_pred))
print("Testing Accuracy:", accuracy_score(y_test, test_pred))

# --- Spam Detection Function ---
def classify_mail(input_mail, threshold=0.6):
    # Extract features
    length = len(input_mail)
    digits = len(re.findall(r'\d', input_mail))
    specials = len(re.findall(r'[^a-zA-Z0-9\s]', input_mail))
    uppers = sum(1 for word in input_mail.split() if word.isupper())

    # TF-IDF transform
    tfidf_features = tfidf.transform([input_mail])
    extra_features = np.array([[length, digits, specials, uppers]])
    combined = hstack([tfidf_features, extra_features])

    # Predict probability of spam
    spam_prob = model.predict_proba(combined)[0][0]  # prob of class 0 (spam)
    prediction = int(spam_prob >= threshold)

    # Visual tag
    if spam_prob > 0.85:
        tag = "🔴 [High Spam Risk]"
    elif spam_prob > 0.5:
        tag = "🟡 [Suspicious]"
    else:
        tag = "🟢 [Safe]"

    # Output
    print("⚠️ SPAM Detected" if prediction == 0 else "✅ HAM (Safe Mail)")
    # print("\u26a0\ufe0f SPAM Detected" if prediction == 0 else "\u2705 HAM (Safe Mail)")
    # print("SPAM Detected" if prediction == 0 else "HAM (Safe Mail)")

    print(tag)
    print(f"""
 Spam Analysis:
- Message Length: {length}
- Digits Count: {digits}
- Special Characters: {specials}
- Uppercase Words: {uppers}
- Spam Probability: {spam_prob:.2f}
- Threshold Used: {threshold}
""")

# --- Test ---
# sample_mail = "Congratulations! You have won $1,000,000 in our international lottery. Click here to claim your prize: www.fakeprize.com. Send your full name and bank details to verify."
# sample_mail="ACT NOW!!! YOU'VE WON $10,000 CASH!!! CLICK HERE >>> http://claimprize-now.xyz <<< TO CLAIM IN 24 HOURS OR LOSE FOREVER!!!"
# classify_mail(sample_mail, threshold=0.6)
sample_mail = '''Congratulations! You have been selected as the lucky winner of a $500 Amazon gift card.

To claim your prize, please click the link below and enter your personal information:
http://fake-claim-reward-now.com

Hurry! This offer expires in 24 hours.'''
classify_mail(sample_mail, threshold=0.6)
