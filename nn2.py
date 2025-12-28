#Importing Numpy
import numpy as np


#Importing Pandas
import pandas as pd


#Importing Matpplotlib
import matplotlib.pyplot as plt



#Importing Tensorflow
import tensorflow as tf


#Importing Keras backend
import tensorflow.keras.backend as K



#Print Tensorflow Version
print(tf.__version__)



#Importing Warnings
import warnings

#Ignoring Warnings
warnings.filterwarnings("ignore")


#Function for getting F1-Score
def get_precision(y_true, y_pred): #taken from old keras source code
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    recall = true_positives / (possible_positives + K.epsilon())
    f1_val = 2*(precision*recall)/(precision+recall+K.epsilon())
    return precision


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
data = df[["Backpain","Vertebra","HeightLost","Posture","Fractures","VitaminD","Age",
"Nutrition","Smoking","Exercise","Result"]].to_numpy()


#All columns except last column are considered as inputs
inputs = data[:,:-1]


#Last Column is considered as outputs
outputs = data[:, -1]



#First Thousand rows are considered for training.
training_data = inputs[:600]


#Training labels are set to the last column values of first thousand rows
training_labels = outputs[:600]



#Remaining Rows, Beyond 600 are considered for testing
test_data = inputs[600:]


#Testing labels are set to the last column values of remaining rows
test_labels = outputs[600:]



#Tensorflow Initiation
tf.keras.backend.clear_session()




#Configure the model
model = tf.keras.models.Sequential([tf.keras.layers.Flatten(), 
                                    tf.keras.layers.Dense(128, activation=tf.nn.relu), 
                                    tf.keras.layers.Dense(64, activation=tf.nn.relu), 
                                    tf.keras.layers.Dense(32, activation=tf.nn.relu)]) 
                                    
									
									
#Comiling the model
model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['accuracy'])



#Creation of the model
model.fit(training_data, training_labels, epochs=100)

#First Test Set Assinment
testSet = [[3,3,1,1,1,2,2,3,2,1]]


#First Test Set Conversion to Pandas Data Frame
test = pd.DataFrame(testSet)


#Prediction on First Test Set Using the Model
predictions = model.predict(test)


#Finding the first test set label
classes=np.argmax(predictions,axis=1)


#printing the first test set label
print('DL Model Prediction on the first test set is:',classes)



#Second Test Set Assinment
testSet = [[1,1,1,1,3,1,2,2,2,3]]


#Second Test Set Conversion to Pandas Data Frame
test = pd.DataFrame(testSet)


#Prediction on Second Test Set Using the Model
predictions =  model.predict(test)


#Finding the second test set label
classes=np.argmax(predictions,axis=1)


#printing the second test set label
print('DL Model Prediction on the second test set is:',classes)

#Third Test Set Assinment
testSet = [[2,3,2,3,1,3,1,1,3,3]]


#Third Test Set Conversion to Pandas Data Frame
test = pd.DataFrame(testSet)


#Prediction on Third Test Set Using the Model
predictions =  model.predict(test)


#Finding the Third test set label
classes=np.argmax(predictions,axis=1)


#printing the Third test set label
print('DL Model Prediction on the Third test set is:',classes)