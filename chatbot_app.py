import streamlit as st
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel, GPT2LMHeadModel, GPT2Tokenizer

device = torch.device("cpu")

# ---------------- BERT ----------------
bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertModel.from_pretrained("bert-base-uncased").to(device)

# ---------------- GPT ----------------
gpt_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)

# ---------------- RNN ----------------
class RNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(768, 256, batch_first=True)
        self.fc = nn.Linear(256, 256)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out)

# ---------------- LSTM ----------------
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(768, 256, batch_first=True)
        self.fc = nn.Linear(256, 256)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out)

rnn_model = RNNModel()
lstm_model = LSTMModel()

# ---------------- 10 QUESTION DATASET ----------------
qa_pairs = {
    "hi": "Hello!",
    "hello": "Hi there!",
    "what is ai": "AI means Artificial Intelligence.",
    "what is ml": "Machine Learning learns from data.",
    "what is deep learning": "Deep Learning uses neural networks.",
    "what is python": "Python is a programming language.",
    "what is chatbot": "A chatbot talks like humans.",
    "what is rnn": "RNN processes sequential data.",
    "what is lstm": "LSTM remembers long sequences.",
    "bye": "Goodbye!"
}

# ---------------- BACKEND FUNCTION ----------------
def get_response(user_input):

    text = user_input.lower()

    # Step 1: BERT encoding
    inputs = bert_tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    bert_out = bert_model(**inputs).last_hidden_state

    # Step 2: RNN processing
    rnn_out = rnn_model(bert_out)

    # Step 3: LSTM processing
    lstm_out = lstm_model(bert_out)

    # Step 4: GPT response (final answer)
    gpt_input = gpt_tokenizer.encode(text, return_tensors="pt")
    gpt_output = gpt_model.generate(gpt_input, max_length=50)
    gpt_response = gpt_tokenizer.decode(gpt_output[0], skip_special_tokens=True)

    # Step 5: If in dataset → return simple answer
    if text in qa_pairs:
        return qa_pairs[text]

    return gpt_response


# ---------------- FRONTEND (STREAMLIT) ----------------
st.title("🤖 AI Chatbot (RNN + LSTM + BERT + GPT)")

if "chat" not in st.session_state:
    st.session_state.chat = []

user_input = st.text_input("Type your message:")

if user_input:
    response = get_response(user_input)

    st.session_state.chat.append(("You", user_input))
    st.session_state.chat.append(("Bot", response))


for sender, msg in st.session_state.chat:
    if sender == "You":
        st.write("🧑 You:", msg)
    else:
        st.write("🤖 Bot:", msg)