from django.shortcuts import render
import numpy as np
import tensorflow as tf
import os
from django.conf import settings

from django.conf import settings
print(settings.BASE_DIR)

MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "saved_model",
    "model_6.h5"
)


model = None

def get_model():
    global model
    if model is None:
        model = tf.keras.models.load_model(MODEL_PATH , compile=False
)
    return model


def home(request):
    prediction = None

    if request.method == "POST":
        try:
            p0 = float(request.POST.get('block_reward'))
            p1 = float(request.POST.get('Price1'))
            p2 = float(request.POST.get('Price2'))
            p3 = float(request.POST.get('Price3'))
            p4 = float(request.POST.get('Price4'))
            p5 = float(request.POST.get('Price5'))
            p6 = float(request.POST.get('Price6'))
            p7 = float(request.POST.get('Price7'))

            input_data = np.array([[p0 ,p1, p2, p3, p4, p5, p6, p7]])
            input_data = input_data.reshape(1, 8, 1)

            model = get_model()
            result = model.predict(input_data)
            prediction = round(float(result[0][0]), 2)

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render(request, "main.html", {"prediction": prediction})

print("MODEL PATH:", MODEL_PATH)
print("EXISTS:", os.path.exists(MODEL_PATH))

print("BASE_DIR:", settings.BASE_DIR)
print("FILES:", os.listdir(settings.BASE_DIR))
