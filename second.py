import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from scipy.sparse import hstack

raw_mail_data=pd.read_csv(r"C:\Users\kushw\Downloads\mail_data.csv")

print(raw_mail_data)
mail_data=raw_mail_data.where((pd.notnull(raw_mail_data)),'')
mail_data.head()
mail_data.shape
mail_data.loc[mail_data['Category']== 'spam','Category',]= 0
mail_data.loc[mail_data['Category']== 'ham','Category',]= 1
# Convert labels to int
mail_data['Category'] = mail_data['Category'].astype(int)

# Add additional features
mail_data['message_length'] = mail_data['Message'].apply(len)
mail_data['digit_count'] = mail_data['Message'].apply(lambda x: len(re.findall(r'\d', x)))
mail_data['special_char_count'] = mail_data['Message'].apply(lambda x: len(re.findall(r'[^a-zA-Z0-9\s]', x)))
mail_data['uppercase_word_count'] = mail_data['Message'].apply(lambda x: sum(1 for word in x.split() if word.isupper()))

x=mail_data['Message']
y=mail_data['Category']

print(x)
print(y)
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=3)
print(x.shape)
print(x_train.shape)
print(x_test.shape)
print(x_train)


# Corrected: lowercase should be a boolean, not a string
feature_extraction = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)

# Fit and transform training data
x_train_features = feature_extraction.fit_transform(x_train)

# Transform test data using the same vectorizer
x_test_features = feature_extraction.transform(x_test)
# Get additional features
train_features = mail_data.loc[x_train.index, ['message_length', 'digit_count', 'special_char_count', 'uppercase_word_count']].values
test_features = mail_data.loc[x_test.index, ['message_length', 'digit_count', 'special_char_count', 'uppercase_word_count']].values

# Combine TF-IDF and additional features
x_train_combined = hstack([x_train_features, train_features])
x_test_combined = hstack([x_test_features, test_features])



# Convert labels to int (make sure y_train and y_test are NumPy arrays or pandas Series)
y_train =y_train.astype(int)

y_test = y_test.astype(int)

print(x_train_features)

model=LogisticRegression()
model.fit(x_train_combined,y_train)

# Accuracy check
train_pred = model.predict(x_train_combined)
test_pred = model.predict(x_test_combined)
print("Training Accuracy:", accuracy_score(y_train, train_pred))
print("Testing Accuracy:", accuracy_score(y_test, test_pred))

def classify_mail(input_mail, threshold=0.5):
    # Extract additional features
    length = len(input_mail)
    digits = len(re.findall(r'\d', input_mail))
    specials = len(re.findall(r'[^a-zA-Z0-9\s]', input_mail))
    uppers = sum(1 for word in input_mail.split() if word.isupper())

    # TF-IDF
    tfidf_features = feature_extraction.transform([input_mail])

    # Extra features
    numerical_features = np.array([[length, digits, specials, uppers]])

    # Combine
    final_features = hstack([tfidf_features, numerical_features])

    # Predict probabilities
    prob = model.predict_proba(final_features)[0][0]  # Probability of being spam (label 0)

    # Classification with custom threshold
    prediction = int(prob >= threshold)

    # Explanation
    explanation = f"""🔍 **Spam Analysis**:
    - Message length: {length}
    - Digits count: {digits}
    - Special characters: {specials}
    - Uppercase words: {uppers}
    - Spam probability: {prob:.2f}
    - Threshold: {threshold}
    """

    # Visual Tag
    if prob > 0.85:
        tag = "🔴 [High Spam Risk]"
    elif prob > 0.5:
        tag = "🟡 [Suspicious]"
    else:
        tag = "🟢 [Safe]"

    # Final Decision
    if prediction == 0:
        result = "⚠️ **SPAM Detected**"
    else:
        result = "✅ **HAM (Safe Mail)**"

    print(result)
    print(tag)
    print(explanation)
sample_mail = import pandas as pd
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
sample_mail = '''Hi Saurabh,

AtomQuest 2025 by Atomberg is your chance to innovate, build, and shine on a national stage. Team up (3–5 members), tackle real-world tech challenges and stand a chance to win PPIs, cash prizes, and national recognition.

What's at stake?

•	Pre-Placement Interviews (PPIs)
For Internships – 2nd/3rd Year UG & 1st Year PG students
For Full-Time Roles – Final Year UG & 2nd Year PG students
•	Cash Prize Pool worth ₹2,00,000
•	Expert Mentorship by Atomberg leaders
•	National Showcase at the Grand Finale in Mumbai
•	Participation Certificates for all participants
Form your team. Pitch your idea. Build your prototype. And unlock career-defining opportunities.

Register Now
Best Regards,
Team Atomberg

'''
classify_mail(sample_mail, threshold=0.6)

classify_mail(sample_mail, threshold=0.6)  # You can adjust threshold between 0.3 (aggressive) and 0.7 (lenient)



