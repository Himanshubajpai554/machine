from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle
import os

app = Flask(__name__)

#define endpoint
@app.route('/',methods = ['GET'])
def home():
    return render_template("inde.html")

def get_clean_data(form_data):
    gestation = float(form_data['gestation'])
    parity = form_data['parity']
    age = float(form_data['age'])
    height = float(form_data['height'])
    weight = float(form_data['weight'])
    smoke = float(form_data['smoke'])
    cleaned_data ={
        'gestation':[gestation],
        'parity': [parity],
        'age':[age],
        'height':[height],
        'weight':[weight], 
        'smoke':[smoke]
    }
    return cleaned_data

@app.route('/predict',methods=['POST'])
def get_prediction():
    baby_data_form = request.form

    baby_data = get_clean_data(baby_data_form)

    #convert into data frame
    baby_df = pd.DataFrame(baby_data)

    #load machine learning model
    
    model_path = os.path.join(os.path.dirname(__file__), "Model", "model.pkl")
    with open(model_path,'rb') as obj:
        model = pickle.load(obj)
    prediction = model.predict(baby_df)

    preOutput = round(float(prediction),2)

    return render_template("inde.html",preOutput=preOutput)


if __name__ == '__main__':
    app.run(debug=True)