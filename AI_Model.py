import time
start = time.time()
import warnings
warnings.filterwarnings('ignore') 

import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
from tqdm.auto import tqdm 
from collections import Counter 
import json 
import mediapipe as mp
import os 
import cv2 
import time
import pickle 

import tensorflow as tf 
from tensorflow import keras 
from tensorflow.keras.preprocessing.text import Tokenizer 
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import Conv1D , Dense , Embedding , Dropout , LayerNormalization , MultiHeadAttention
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.optimizers import Adam

gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    print("Name:", gpu.name, "  Type:", gpu.device_type)
    
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils   

#load tokenizer using pickle
with open("Qatartokenizer_data.pkl", 'rb') as f:
    data = pickle.load(f)
    tokenizer = data['tokenizer']
    num_words = data['num_words']
    maxlen = data['maxlen']
    
class LandmarkEmbedding(tf.keras.layers.Layer) : 
    def __init__(self , embedding_dim) : 
        super(LandmarkEmbedding , self).__init__() 
        
        self.conv1 = Conv1D(
            embedding_dim , 11 , strides = 2 , padding = 'same' , activation = 'relu'
        )
        
        self.conv2 = Conv1D(
            embedding_dim , 11 , strides = 2 , padding = 'same' , activation = 'relu'
        )
        
        self.conv3 = Conv1D(
            embedding_dim , 11 , strides = 2 , padding = 'same' , activation = 'relu'
        )
        
        
    def call(self , x) : 
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        # print(x.shape)
        return x
    
class EncoderBlock(tf.keras.layers.Layer) : 
    def __init__(self , embedding_dim , num_heads , fc_dim , dropout_rate = 0.1) : 
        super(EncoderBlock , self).__init__() 
        
        self.MHA = MultiHeadAttention(num_heads=num_heads , key_dim=embedding_dim) 
        
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6) 
        
        self.dropout1 = Dropout(dropout_rate) 
        self.dropout2 = Dropout(dropout_rate) 
        
        self.fc = tf.keras.Sequential([
            Dense(fc_dim , activation = 'relu') , 
            Dense(embedding_dim)
        ]) 
        
    def call(self , x) : 
        
        attn_out = self.MHA(x , x) 
        attn_out = self.dropout1(attn_out) 
        out1 = self.norm1(x + attn_out) 
        
        fc_out = self.dropout2(self.fc(out1)) 
        
        enc_out = self.norm2(out1 + fc_out) 
        
        return enc_out
    
class Encoder(tf.keras.layers.Layer) : 
    def __init__(
        self , 
        num_layers , 
        embedding_dim , 
        num_heads , 
        fc_dim ,  
        dropout_rate = 0.1
    ) : 
        super(Encoder , self).__init__() 
        
        self.num_layers = num_layers 
        
        self.enc_input = LandmarkEmbedding(embedding_dim)
        
        self.enc_layers = [EncoderBlock(embedding_dim , num_heads , fc_dim , dropout_rate)
                          for _ in range(num_layers)] 
        
        self.dropout = Dropout(dropout_rate)
        
    def call(self , x) : 
        
        x = self.enc_input(x)
        
        for i in range(self.num_layers) : 
            x = self.enc_layers[i](x) 
            
        return x # (batch_size , seqlen , embedding_dim)
    
class DecoderBlock(tf.keras.layers.Layer) : 
    def __init__(self , embedding_dim , num_heads , fc_dim , dropout_rate = 0.1) : 
        super(DecoderBlock , self).__init__() 
        
        self.MHA1 = MultiHeadAttention(num_heads=num_heads , key_dim=embedding_dim)
        self.MHA2 = MultiHeadAttention(num_heads=num_heads , key_dim=embedding_dim)
        
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6) 
        self.norm3 = LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = Dropout(0.5) 
        self.dropout2 = Dropout(dropout_rate) 
        self.dropout3 = Dropout(dropout_rate)
        
        self.fc = tf.keras.Sequential([
            Dense(fc_dim , activation = 'relu') , 
            Dense(embedding_dim)
        ])
        
    def look_ahead_mask(self , trg) : 
        batch_size = tf.shape(trg)[0] 
        seqlen = tf.shape(trg)[1] 
        
        i = tf.range(seqlen)[:, None]
        j = tf.range(seqlen)
        m = i >= j - seqlen + seqlen
        mask = tf.cast(m, tf.bool)
        mask = tf.reshape(mask, [1, seqlen, seqlen])
        mult = tf.concat(
            [batch_size[..., tf.newaxis], tf.constant([1, 1], dtype=tf.int32)], 0
        )
        
        return tf.tile(mask, mult)
        
    def call(self , x , enc_output) : 
        mask = self.look_ahead_mask(x) 
        
        attn1 = self.MHA1(x , x , attention_mask = mask) 
        attn1 = self.dropout1(attn1) 
        out1 = self.norm1(attn1 + x) 
        
        attn2 = self.MHA2(out1 , enc_output) 
        attn2 = self.dropout2(attn2) 
        out2 = self.norm2(attn2 + out1) 
        
        fc_out = self.dropout3(self.fc(out2)) 
        
        dec_out = self.norm3(fc_out + out2) 
        
        return dec_out
    
class Decoder(tf.keras.layers.Layer) : 
    def __init__(
        self , 
        num_layers ,
        embedding_dim , 
        num_heads , 
        fc_dim , 
        trg_vocab_size , 
        max_length , 
        dropout_rate = 0.1
    ) : 
        super(Decoder , self).__init__() 
        
        self.num_layers = num_layers 
        
        self.embedding = Embedding(trg_vocab_size , embedding_dim) 
        self.pos_encoding = Embedding(max_length , embedding_dim) 
        
        self.dec_layers = [DecoderBlock(embedding_dim , num_heads , fc_dim , dropout_rate)
                          for _ in range(num_layers)] 
        
        self.dropout = Dropout(dropout_rate)
        
    def call(self , trg , enc_output) : 
        batch_size = tf.shape(trg)[0] 
        seqlen = tf.shape(trg)[1]
        
        positions = tf.range(start=0, limit=seqlen, delta=1) 
        positions = tf.expand_dims(positions , axis = 0) 
        positions = tf.tile(positions , [batch_size , 1])
        
        x = self.dropout((self.embedding(trg) + self.pos_encoding(positions)))  
        
        for i in range(self.num_layers) : 
            x = self.dec_layers[i](x , enc_output)
        
        return x # (batch_size , seqlen , embedding_dim)


class Transformer(Model) : 
    def __init__(
        self , 
        num_layers,
        embedding_dim , 
        num_heads , 
        fc_dim , 
        trg_vocab_size , 
        trg_max_length , 
        dropout_rate = 0.1 
    ) : 
        super(Transformer , self).__init__() 
        
        self.encoder = Encoder(
            num_layers , 
            embedding_dim , 
            num_heads , 
            fc_dim ,  
            dropout_rate 
        )
        
        self.decoder = Decoder(
            num_layers , 
            embedding_dim , 
            num_heads , 
            fc_dim , 
            trg_vocab_size , 
            trg_max_length , 
            dropout_rate
        ) 
        
        self.fc_out = Dense(trg_vocab_size) 
        
    def call(self , src , trg) : 
        
        enc_output = self.encoder(src) 
        
        dec_output = self.decoder(trg , enc_output) 
        
        out = self.fc_out(dec_output) 
        
        return out
    
# set hyperparameters
# EPOCHS = 500
EMBEDDING_DIM = 256 
FC_DIM = 512
NUM_LAYERS = 4
NUM_HEADS = 8 
TRG_VOCAB_SIZE = len(tokenizer.word_index)
TRG_MAXLEN = maxlen
# LR = 0.0001 
DROPOUT_RATE = 0.1 
model = Transformer(
    NUM_LAYERS , 
    EMBEDDING_DIM , 
    NUM_HEADS , 
    FC_DIM , 
    TRG_VOCAB_SIZE ,  
    TRG_MAXLEN , 
    DROPOUT_RATE)

temp_trg_out = model(np.zeros((1,1122, 1662)),np.zeros((1,12),dtype=int))
model.summary() 

model.load_weights("QATAR MODEL ALL VAL_weights.h5")

def mediapipe_detections(img, model):
    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    results = model.process(img)
    return results
    
def extract_keypoints(results):
    pose = np.array([[res.x,res.y,res.z,res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)#132
    face = np.array([[res.x,res.y,res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)#1404
    left_hand = np.array([[res.x,res.y,res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)#63
    right_hand = np.array([[res.x,res.y,res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)#63
    return pose,face,left_hand,right_hand

def extract_landmarks(vid , json_output_dir) : 
    cap = cv2.VideoCapture(vid) 
    vid_landmark = []

    if not cap.isOpened():
        print("Error: Could not open video.")
        exit()

    with mp_holistic.Holistic(min_detection_confidence=0.5 , min_tracking_confidence=0.5,model_complexity=0) as holistic : 
        j = 0
        while True : 
            ret , frame = cap.read() 
            
            if not ret:
                break 
                
            results = mediapipe_detections(frame , holistic) 
            
            
            pose,face,left_hand,right_hand = extract_keypoints(results)
            data = {
                        "pose": pose.tolist(),
                        "face": face.tolist(),
                        "left_hand": left_hand.tolist(),
                        "right_hand": right_hand.tolist()
                   }
            
            os.makedirs(json_output_dir,exist_ok=True)
            filename = f"{json_output_dir}/Frame {j+1}.json"
            
            
            with open(filename , 'w') as file : 
                json.dump(data , file , indent = 4) 
                 
            j = j + 1 
            
            # Break the loop when 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break    
        
        cap.release()
        cv2.destroyAllWindows()
        
def padding_func(landmark_dir , padding_dim) :

    
    zero_filled_content = {
    "pose": [0] * 132,  
    "face": [0] * 1404 , 
    'left_hand' : [0] * 63  ,
    'right_hand' : [0] * 63
    } 

    json_files = [f for f in os.listdir(landmark_dir) if f.endswith('.json')]
    num_files = len(json_files)

    if num_files < padding_dim:
        for i in tqdm(range(num_files, padding_dim)):
            with open(os.path.join(landmark_dir, f'Frame {i+1}.json'), 'w') as json_file: 
                json.dump(zero_filled_content, json_file)
                
def ReadLandmark_JSON(landmark_dir) : 
    keypoints_files = [os.path.join(landmark_dir , frame) for frame in os.listdir(landmark_dir)] 

    keypoints = []
    for frame in tqdm(keypoints_files) : 
        with open(frame , 'r') as f : 
            keypoint = json.load(f)  # 1662 landmark (132 pose , 1404 face , 63 for each hand)
        
        keypoint = pd.json_normalize(keypoint)
        
        keypoints.append(keypoint['pose'][0] + keypoint['face'][0] + keypoint['left_hand'][0] + keypoint['right_hand'][0])

    keypoints = np.array(keypoints) 

    return keypoints 


def reverse_sentence(sentence):
    # Split the sentence into words
    words = sentence.split()
    # Reverse the order of words
    reversed_words = reversed(words)
    # Join the reversed words back into a sentence
    reversed_sentence = ' '.join(reversed_words)
    return reversed_sentence

def evaluate(vid_dir) : 
    extract_landmarks(vid_dir , r"landmarks")
    PADDING_DIM = 1122
    padding_func(r"landmarks" , PADDING_DIM) 
    vid_keypoints = ReadLandmark_JSON(r"landmarks") 

    encoder_input = tf.expand_dims(vid_keypoints , 0) 
    decoder_input = tokenizer.texts_to_sequences(['sos'])
    decoder_input = tf.convert_to_tensor(np.array(decoder_input) , dtype = tf.int64) 
    for i in tqdm(range(maxlen)) : 
        preds = model(encoder_input , decoder_input) 

        preds = preds[: , -1: , :] # (batch_size, 1, vocab_size) 
        predicted_id = tf.cast(tf.argmax(preds, axis=-1), tf.int64) 
        
        if predicted_id == tokenizer.word_index['eos'] : 
            result = tf.squeeze(decoder_input , axis = 0)
            pred_sent = ' '.join([tokenizer.index_word[idx] for idx in result.numpy() if idx != 0 and idx != 2 and idx !=3])
            pred_sent = reverse_sentence(pred_sent)
            return pred_sent
        decoder_input = tf.concat([decoder_input, predicted_id], axis=1)

    result = tf.squeeze(decoder_input, axis=0)
    pred_sent = ' '.join([tokenizer.index_word[idx] for idx in result.numpy() if idx != 0 and idx != 2 and idx !=3])
    pred_sent = reverse_sentence(pred_sent) 
    return pred_sent




from flask import Flask, request, jsonify
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)  #  routes

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/flask-api', methods=['POST'])
def index():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    m = request.form.get('model')
    print('l', m)
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Ensure the upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    
    # Save the file to the specified location
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # Process the file
    result = evaluate(file_path)

    # Remove the file after processing (optional)
    os.remove(file_path)

    return jsonify({'result': result})


if __name__ == "__main__":
    app.run(debug=True, port=5001)

