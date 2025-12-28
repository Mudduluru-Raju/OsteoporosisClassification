import numpy as np
import pandas as pd
from sklearn import *
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.metrics import accuracy_score
#Read the dataset into a dataframe
df = pd.read_csv('osteoset.csv')


#Mapping of Backpain
df["Backpain"] = df["Backpain"].map({'SevereBackpain':3 ,'LowBackpain':2, 'NoBackpain':1})


#Mapping of Vertebra
df["Vertebra"] = df["Vertebra"].map({'CollapsedVertebra':3 ,'BendedVertebra':2, 'NormalVertebra':1})


#Mapping of HeightLost
df["HeightLost"] = df["HeightLost"].map({'HeightLost':3 ,'LowHeightLost':2, 'NoHeightLost':1})


#Mapping of Posture
df["Posture"] = df["Posture"].map({'StoopedPosture':3 ,'CurvedPosture':2, 'NormalPosture':1})


#Mapping of Fractures
df["Fractures"] = df["Fractures"].map({'FrequentFractures':3 ,'RareFractures':2, 'NoFractures':1})


#Mapping of VitaminD
df["VitaminD"] = df["VitaminD"].map({'DBelow12ng':3 ,'Dbetween13to20':2, 'DAbove20':1})


#Mapping of Age
df["Age"] = df["Age"].map({'AgeAbove60':3 ,'Age50to60':2, 'AgeBelow50':1})


#Mapping of Nutrition
df["Nutrition"] = df["Nutrition"].map({'PoorNutrition':3 ,'LowNutrition':2, 'GoodNutrition':1})


#Mapping of Smoking
df["Smoking"] = df["Smoking"].map({'ChainSmoker':3 ,'LowSmoking':2, 'NoSmoking':1})


#Mapping of Exercise
df["Exercise"] = df["Exercise"].map({'NoExercise':3 ,'LessThanHour':2, 'MoreThanHour':1})

#Mapping of Result
df["Result"] = df["Result"].map({'Osteoporosis':2 ,'Osteopenia':1, 'Normal':0})


#Creation of data as numpy array
data = df[["Backpain","Vertebra","HeightLost","Posture","Fractures","VitaminD","Age","Nutrition","Smoking","Exercise","Result"]].to_numpy()

inputs = data[:,:-1]
outputs = data[:, -1]
training_inputs = inputs[:600]
training_outputs = outputs[:600]
testing_inputs = inputs[600:]
testing_outputs = outputs[600:]
classifier = GaussianProcessClassifier()
classifier.fit(training_inputs, training_outputs)
#First Test Set Assinment
testSet = [[3,3,1,1,1,2,2,3,2,1]]


#First Test Set Conversion to Pandas Data Frame
test = pd.DataFrame(testSet)


#Prediction on First Test Set Using the Model
predictions = classifier.predict(test)


#printing the first test set label
print('GPC Model Prediction on the first test set is:',predictions)



#Second Test Set Assinment
testSet = [[1,1,1,1,3,1,2,2,2,3]]


#Second Test Set Conversion to Pandas Data Frame
test = pd.DataFrame(testSet)


#Prediction on Second Test Set Using the Model
predictions =  classifier.predict(test)


#printing the second test set label
print('GPC Model Prediction on the second test set is:',predictions)

#Third Test Set Assinment
testSet = [[2,3,2,3,1,3,1,1,3,3]]


#Third Test Set Conversion to Pandas Data Frame
test = pd.DataFrame(testSet)


#Prediction on Third Test Set Using the Model
predictions =  classifier.predict(test)


#printing the Third test set label
print('GPC Model Prediction on the Third test set is:',predictions)