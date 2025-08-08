import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model=tf.keras.models.load_model('waste_classfiler_model.h5')
class_names= ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def predict_wastage(img):
    img=img.resize((224,224))
    img_arr=image.img_to_array(img)
    img_arr=np.expand_dims(img_arr,axis=0)
    img_arr=preprocess_input(img_arr)
    #predict
    prediction=model.predict(img_arr)[0]
    prediction_class = class_names[np.argmax(prediction)]

    confidence=float(np.max(prediction))*100
    probs={cls:float(prob) for cls,prob in zip(class_names,prediction)}
    return prediction_class,confidence,probs

with gr.Blocks() as demo:
    gr.Markdown("Waste Classification")
    with gr.Row():
        img_input=gr.Image(type="pil",label="upload an image")
        with gr.Column():
            out_class=gr.Textbox(label="predicted class")
            out_conf=gr.Number(label="Confidence level")
            out_prob=gr.Label(label="class probability")
    btn=gr.Button("classify")
    btn.click(fn=predict_wastage,inputs=img_input,outputs=[out_class,out_conf,out_prob])
demo.launch()
