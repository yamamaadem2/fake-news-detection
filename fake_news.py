# ------------------ IMPORT LIBRARIES ------------------

import pandas as pd              # used to load and work with datasets
import re                        # used for text cleaning with regular expressions
import matplotlib.pyplot as plt  # used to create plots
import seaborn as sns            # used to make plots look nicer

from sklearn.model_selection import train_test_split   # splits data into training and testing
from sklearn.feature_extraction.text import TfidfVectorizer  # converts text into numbers
from sklearn.naive_bayes import MultinomialNB           # Naive Bayes model
from sklearn.linear_model import LogisticRegression     # Logistic Regression model
from sklearn.svm import LinearSVC                       # Support Vector Machine model
from sklearn.ensemble import RandomForestClassifier     # Random Forest model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
# metrics used to evaluate models


# ------------------ TEXT CLEANING FUNCTION ------------------

def clean_text(text):                 # define a function to clean text
    if not isinstance(text, str):     # check if the input is not text
        return ""                     # return empty text if not valid
    text = text.lower()               # convert text to lowercase
    text = re.sub(r'\W', ' ', text)   # remove special characters
    text = re.sub(r'\d', ' ', text)   # remove numbers
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    return text.strip()               # remove spaces at the start and end


# ------------------ LOAD DATA ------------------

fake = pd.read_csv("data/Fake.csv")   # load fake news dataset
true = pd.read_csv("data/True.csv")   # load real news dataset

fake["label"] = 0                     # assign label 0 to fake news
true["label"] = 1                     # assign label 1 to real news

data = pd.concat([fake, true], ignore_index=True)  # combine both datasets into one

data.drop_duplicates(subset="text", inplace=True)  # remove duplicate articles
data = data.dropna(subset=["text", "label"])       # remove rows with missing values
data = data[data["text"].str.strip() != ""]        # remove empty text rows

data["text"] = data["text"].apply(clean_text)      # clean all text data
data = data.sample(frac=1, random_state=42)        # shuffle the dataset
data = data.reset_index(drop=True)                 # reset index after shuffling

X = data["text"]                    # features (news text)
y = data["label"]                   # target (fake or real)


# ------------------ TRAIN / TEST SPLIT ------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,                            # features and labels
    test_size=0.2,                   # 20% test data
    random_state=42                  # fixed randomness for same results
)


# ------------------ TF-IDF VECTORIZATION ------------------

vectorizer = TfidfVectorizer(
    stop_words="english",            # remove common English words
    max_df=0.7,                      # remove very frequent words
    max_features=10000               # limit number of features
)

X_train_tfidf = vectorizer.fit_transform(X_train)  # learn vocabulary and transform training data
X_test_tfidf = vectorizer.transform(X_test)        # transform test data using same vocabulary


# ------------------ DEFINE MODELS ------------------

models = {
    "Naive Bayes": MultinomialNB(),                              # probabilistic classifier
    "Logistic Regression": LogisticRegression(max_iter=1000),   # linear classifier
    "SVM": LinearSVC(),                                         # margin-based classifier
    "Random Forest": RandomForestClassifier(
        n_estimators=200,                                       # number of trees
        random_state=42                                         # fixed randomness
    )
}


# ------------------ TRAIN MODELS AND STORE RESULTS ------------------

metrics = []            # list to store model performance results
conf_matrices = {}      # dictionary to store confusion matrices

for name, model in models.items():            # loop through each model
    model.fit(X_train_tfidf, y_train)         # train the model
    predictions = model.predict(X_test_tfidf) # predict test data

    metrics.append({                          # save evaluation metrics
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1-score": f1_score(y_test, predictions)
    })

    conf_matrices[name] = confusion_matrix(y_test, predictions)  # save confusion matrix


# ------------------ PRINT RESULTS ------------------

results_df = pd.DataFrame(metrics)    # convert metrics list to DataFrame

print("\nMODEL PERFORMANCE RESULTS")  # print title
print("-" * 50)                       # print separator
print(results_df.to_string(index=False))  # print results table


# ------------------ FIGURE 1: MODEL PERFORMANCE ------------------

ax = results_df.set_index("Model").plot(
    kind="bar",                       # bar chart
    figsize=(10, 6)                   # figure size
)

ax.set_title("Model Performance Comparison")  # set plot title
ax.set_ylabel("Score")                        # set y-axis label
ax.set_ylim(0, 1)                             # set score range
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)  # keep labels horizontal
ax.grid(axis="y")                             # add grid lines

plt.tight_layout()                            # adjust layout
plt.savefig("figure_1_model_performance.png")# save the figure
plt.close()                                  # close the plot


# ------------------ FIGURE 2: CONFUSION MATRICES ------------------

plt.figure(figsize=(10, 8))                   # create a new figure

for i, (name, cm) in enumerate(conf_matrices.items(), 1):  # loop matrices
    plt.subplot(2, 2, i)                      # create subplot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)  # draw heatmap
    plt.title(name)                           # set subplot title
    plt.xlabel("Predicted")                   # x-axis label
    plt.ylabel("Actual")                      # y-axis label

plt.suptitle("Confusion Matrices for All Models", fontsize=14)  # main title
plt.tight_layout()                            # adjust spacing
plt.savefig("figure_2_confusion_matrices.png")  # save the figure
plt.close()                                  # close the plot
