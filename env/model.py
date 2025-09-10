from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

import pickle

data = load_iris()

x,y=  data.data,data.target

model= LogisticRegression()
model.fit(x,y)

with open('model.pkl','wb') as f:
    pickle.dump(model,f)