# import pickle
# from flask import Flask, request, jsonify, render_template
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import StandardScaler

# application = Flask(__name__)
# app=application

# ## import ridge regression and standard scaler pickle
# ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
# standard_scaler = pickle.load(open('models/scaler.pkl', 'rb'))

# @app.route('/')
# def index():
#     return render_template("index.html")

# @app.route('/predicdata',methods=['GET','POST'])
# def predict_datapoint():
   

#     if request.method=="POST":
#         Temperature=float(request.form.get('Temperature'))
#         RH = float(request.form.get('RH'))
#         Ws = float(request.form.get('Ws'))
#         Rain = float(request.form.get('Rain'))
#         FFMC = float(request.form.get('FFMC'))
#         DMC = float(request.form.get('DMC'))
#         ISI = float(request.form.get('ISI'))
#         Classes = float(request.form.get('Classes'))
#         Region = float(request.form.get('Region'))

#         new_data_scaled=standard_scaler.transform([[Temperature,RH,Ws,Rain,FFMC,ISI,Classes,Region]])
#         result=ridge_model.predict(new_data_scaled)

#         return render_template('home.html',results=result[0])

        
#     else:
#         return render_template('home.html')


# if __name__ == '__main__':
#     app.run(host="0.0.0.0")


import pickle
from flask import Flask, request, render_template
import numpy as np

application = Flask(__name__)
app = application

# Import ridge regression and standard scaler pickle
# Make sure these paths are correct relative to app.py
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
standard_scaler = pickle.load(open('models/scale.pkl', 'rb'))

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predicdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":
        try:
            # Extracting and cleaning data
            Temperature = float(request.form.get('Temperature').replace(',', '.'))
            RH = float(request.form.get('RH').replace(',', '.'))
            Ws = float(request.form.get('Ws').replace(',', '.'))
            Rain = float(request.form.get('Rain').replace(',', '.'))
            FFMC = float(request.form.get('FFMC').replace(',', '.'))
            DMC = float(request.form.get('DMC').replace(',', '.'))
            ISI = float(request.form.get('ISI').replace(',', '.'))
            Classes = float(request.form.get('Classes').replace(',', '.'))
            Region = float(request.form.get('Region').replace(',', '.'))

            # Scaling data
            # Note: Ensure this list order matches your training data columns!
            new_data_scaled = standard_scaler.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
            
            # Predicting
            result = ridge_model.predict(new_data_scaled)

            # Rounding for a cleaner UI output
            final_result = round(result[0], 2)

            return render_template('home.html', results=final_result)
        
        except Exception as e:
            return render_template('home.html', results=f"Error: {str(e)}")
    
    return render_template('home.html')

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)