# Importing modules
import numpy as np
import streamlit as st
import cv2
import pandas as pd
from collections import Counter
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D


# ===================== DATA PREP =====================
df = pd.read_csv("muse_v3.csv")

df['link'] = df['lastfm_url']
df['name'] = df['track']
df['emotional'] = df['number_of_emotion_tags']
df['pleasant'] = df['valence_tags']

df = df[['name','emotional','pleasant','link','artist']]
df = df.sort_values(by=["emotional", "pleasant"])
df.reset_index()

# Divide into emotion categories
df_sad = df[:18000]
df_fear = df[18000:36000]
df_angry = df[36000:54000]
df_neutral = df[54000:72000]
df_happy = df[72000:]


# ===================== FUNCTIONS =====================
def fun(list):
    data = pd.DataFrame()
    if len(list) == 1:
        v = list[0]
        t = 30
        if v == 'Neutral':
            data = pd.concat([data, df_neutral.sample(n=t)], ignore_index=True)
        elif v == 'Angry':
            data = pd.concat([data, df_angry.sample(n=t)], ignore_index=True)
        elif v == 'Fearful':
            data = pd.concat([data, df_fear.sample(n=t)], ignore_index=True)
        elif v == 'Happy':
            data = pd.concat([data, df_happy.sample(n=t)], ignore_index=True)
        else:
            data = pd.concat([data, df_sad.sample(n=t)], ignore_index=True)

    elif len(list) == 2:
        times = [30,20]
        for i in range(len(list)):
            v = list[i]
            t = times[i]
            if v == 'Neutral':
                data = pd.concat([data, df_neutral.sample(n=t)], ignore_index=True)
            elif v == 'Angry':    
                data = pd.concat([data, df_angry.sample(n=t)], ignore_index=True)
            elif v == 'Fearful':              
                data = pd.concat([data, df_fear.sample(n=t)], ignore_index=True)
            elif v == 'Happy':             
                data = pd.concat([data, df_happy.sample(n=t)], ignore_index=True)
            else:              
               data = pd.concat([df_sad.sample(n=t)])
    else:
        # fallback for multi-emotions
        data = pd.concat([df.sample(n=30)])
    return data


def pre(l):
    emotion_counts = Counter(l)
    result = []
    for emotion, count in emotion_counts.items():
        result.extend([emotion] * count)

    ul = []
    for x in result:
        if x not in ul:
            ul.append(x)
    return ul


# ===================== MODEL =====================
model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48,48,1)))
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))
model.add(Flatten())
model.add(Dense(1024, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(7, activation='softmax'))

model.load_weights('model.h5')

emotion_dict = {
    0: "Angry", 
    1: "Disgusted", 
    2: "Fearful", 
    3: "Happy", 
    4: "Neutral", 
    5: "Sad", 
    6: "Surprised"
}

# Emotion → Genre mapping
genre_dict = {
    "Angry": "Rock / Metal 🤘",
    "Disgusted": "Alternative / Experimental 🎭",
    "Fearful": "Ambient / Classical 🎻",
    "Happy": "Pop / Dance 🎉",
    "Neutral": "Jazz / Chill 🎷",
    "Sad": "Lo-fi / Acoustic 🎶",
    "Surprised": "EDM / Electronic 🎧"
}

cv2.ocl.setUseOpenCL(False)
cap = cv2.VideoCapture(0)


# ===================== STREAMLIT FRONTEND =====================

# --- Custom CSS Styling ---
st.markdown("""
    <style>
    body {
        background: linear-gradient(135deg, #1f1c2c, #928DAB);
        background-attachment: fixed;
    }
    h2 {
        font-family: 'Trebuchet MS', sans-serif;
        font-size: 36px !important;
        color: #f1f1f1 !important;
    }
    h4, h5 {
        font-family: 'Arial', sans-serif;
    }
    .song-card {
        background: rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 20px;
        margin: 15px auto;
        width: 80%;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: transform 0.2s ease-in-out, box-shadow 0.3s;
    }
    .song-card:hover {
        transform: scale(1.03);
        box-shadow: 0 6px 20px rgba(255,215,0,0.4);
        background: rgba(255,255,255,0.15);
    }
    .song-link {
        font-size: 20px;
        font-weight: bold;
        color: #FFD700 !important;
        text-decoration: none;
    }
    .artist {
        color: #d0d0d0;
        font-style: italic;
    }
    div.stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #ff8c00, #e52e71);
        color: white;
        font-weight: bold;
        font-size: 18px;
        border-radius: 12px;
        height: 3em;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #e52e71, #ff8c00);
        transform: scale(1.05);
    }
    </style>
""", unsafe_allow_html=True)


# --- Title ---
st.markdown("<h2 style='text-align: center;'>🎶 Emotion-Based Music Recommendation 🎶</h2>", unsafe_allow_html=True)
st.markdown("<h5 style='text-align: center; color: #e0e0e0;'>Click below to scan your emotions and get personalized music</h5>", unsafe_allow_html=True)

col1, col2, col3 = st.columns([1,2,1])
list = []
detected_emotion = None

with col2:
    if st.button("📷 SCAN EMOTION"):
        st.info("📡 Detecting your emotion... Please look at the camera 👀")
        count = 0
        list.clear()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")          
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)        
            faces = face.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)          
            count += 1

            for (x, y, w, h) in faces:               
                roi_gray = gray[y:y + h, x:x + w]               
                cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)             
                prediction = model.predict(cropped_img)             
                max_index = int(np.argmax(prediction))

                detected_emotion = emotion_dict[max_index]
                list.append(detected_emotion)

                cv2.putText(frame, detected_emotion, (x + 20, y - 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)              
                cv2.imshow('Video', cv2.resize(frame, (1000, 700), interpolation=cv2.INTER_CUBIC))

            if cv2.waitKey(1) & 0xFF == ord('s'):
                break
            if count >= 20:
                break

        cap.release()
        cv2.destroyAllWindows()

        list = pre(list)
        if detected_emotion:
            st.success(f"🎭 Detected Emotion: *{detected_emotion}*")
            st.info(f"🎶 Recommended Genre: {genre_dict.get(detected_emotion, 'Mixed Vibes')}")

# --- Recommendations ---
st.markdown("<h3 style='text-align: center; color: white;'>🎧 Recommended Songs for You</h3>", unsafe_allow_html=True)

try:
    if list:
        new_df = fun(list)
        for l,a,n,i in zip(new_df["link"], new_df['artist'], new_df['name'], range(30)):
            st.markdown(f"""
                <div class="song-card">
                    <a href="{l}" class="song-link" target="_blank"> {i+1}. {n}</a>
                    <div class="artist">by {a}</div>
                </div>
            """, unsafe_allow_html=True)
except:
    st.warning("⚠ No songs available right now. Try scanning again!")