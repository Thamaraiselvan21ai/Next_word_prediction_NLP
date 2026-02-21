import streamlit as st
import numpy as np
import pickle
import sys
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re

# Page config
st.set_page_config(
    page_title="🧠 NEXT WORD PREDICTER",
    page_icon="✨",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
        color: white;
    }
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
        background-color: #262730;
        color: white;
        font-size: 18px;
    }
    .sentence-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 25px;
        border-radius: 15px;
        margin: 15px 0;
        font-size: 20px;
        line-height: 1.6;
        box-shadow: 0 8px 16px rgba(0,0,0,0.3);
    }
    .word-highlight {
        background-color: #ffd700;
        color: #000;
        padding: 2px 8px;
        border-radius: 5px;
        font-weight: bold;
    }
    .option-box {
        background-color: #1e1e2e;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #667eea;
        cursor: pointer;
        transition: all 0.3s;
    }
    .option-box:hover {
        background-color: #2a2a3a;
        transform: translateX(5px);
    }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 AI Sentence Completion Engine")
st.markdown("**Generate complete, meaningful sentences with advanced AI**")

# Legacy Keras patch
def patch_keras_legacy():
    try:
        from tensorflow.keras.preprocessing import text
        if 'keras.src.legacy' not in sys.modules:
            sys.modules['keras.src.legacy'] = type('module', (), {})()
            sys.modules['keras.src.legacy.preprocessing'] = type('module', (), {})()
            sys.modules['keras.src.legacy.preprocessing.text'] = text
        if 'keras.preprocessing' not in sys.modules:
            sys.modules['keras.preprocessing'] = type('module', (), {})()
            sys.modules['keras.preprocessing.text'] = text
    except:
        pass

patch_keras_legacy()

@st.cache_resource
def load_artifacts():
    """Load model and tokenizer"""
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    
    vocab_size = len(tokenizer.word_index) + 1
    
    model = Sequential([
        Embedding(vocab_size, 128, input_length=45),
        LSTM(150),
        Dense(vocab_size, activation='softmax')
    ])
    
    try:
        model.load_weights("model.h5")
    except:
        for lstm_size in [100, 128, 150, 200, 256]:
            try:
                model = Sequential([
                    Embedding(vocab_size, 128, input_length=45),
                    LSTM(lstm_size),
                    Dense(vocab_size, activation='softmax')
                ])
                model.load_weights("model.h5")
                break
            except:
                continue
    
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    return model, tokenizer

model, tokenizer = load_artifacts()
max_sequence_len = model.input_shape[1]
index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}
word_to_index = tokenizer.word_index

# ========== GRAMMAR AND CONTEXT RULES ==========

SENTENCE_ENDERS = {'.', '!', '?'}
ARTICLES = {'a', 'an', 'the'}
PREPOSITIONS = {'in', 'on', 'at', 'to', 'for', 'with', 'from', 'by', 'about', 'of', 'up', 'down', 'into', 'over', 'under'}
CONJUNCTIONS = {'and', 'but', 'or', 'so', 'because', 'although', 'while', 'if', 'when'}
MODAL_VERBS = {'can', 'could', 'may', 'might', 'will', 'would', 'shall', 'should', 'must'}
AUXILIARY_VERBS = {'is', 'are', 'was', 'were', 'am', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did'}
COMMON_NOUNS = {
    'time', 'year', 'people', 'way', 'day', 'man', 'thing', 'woman', 'life', 'child',
    'world', 'school', 'house', 'family', 'student', 'group', 'country', 'problem',
    'hand', 'place', 'work', 'week', 'company', 'system', 'program', 'question',
    'government', 'number', 'night', 'point', 'home', 'water', 'room', 'mother',
    'area', 'money', 'story', 'fact', 'month', 'food', 'book', 'eye', 'job', 'word'
}
COMMON_VERBS = {
    'go', 'going', 'get', 'getting', 'make', 'making', 'know', 'knowing', 'think', 'thinking',
    'take', 'taking', 'see', 'seeing', 'come', 'coming', 'want', 'wanting', 'use', 'using',
    'find', 'finding', 'give', 'giving', 'tell', 'telling', 'work', 'working', 'call', 'calling',
    'try', 'trying', 'feel', 'feeling', 'leave', 'leaving', 'put', 'putting', 'eat', 'eating',
    'live', 'living', 'play', 'playing', 'move', 'moving', 'love', 'loving', 'run', 'running'
}
COMMON_ADJECTIVES = {
    'good', 'great', 'new', 'old', 'big', 'small', 'large', 'little', 'long', 'short',
    'high', 'low', 'happy', 'sad', 'beautiful', 'nice', 'bad', 'best', 'better', 'important',
    'young', 'early', 'late', 'easy', 'hard', 'different', 'special', 'wonderful', 'amazing'
}

def should_continue_sentence(text):
    """Check if sentence should continue"""
    text = text.strip()
    
    # Don't continue if ends with sentence ender
    if text and text[-1] in SENTENCE_ENDERS:
        return False
    
    # Continue if too short
    words = text.split()
    if len(words) < 4:
        return True
    
    # Continue if ends with incomplete phrase
    last_word = words[-1].lower()
    if last_word in ARTICLES | PREPOSITIONS | CONJUNCTIONS | MODAL_VERBS | AUXILIARY_VERBS:
        return True
    
    return True

def get_grammar_context(text):
    """Analyze grammatical context of text"""
    words = text.lower().strip().split()
    if not words:
        return 'start'
    
    last_word = words[-1]
    
    # After articles → expect noun/adjective
    if last_word in ARTICLES:
        return 'after_article'
    
    # After auxiliary/modal → expect verb
    if last_word in AUXILIARY_VERBS | MODAL_VERBS:
        return 'after_auxiliary'
    
    # After preposition → expect noun/pronoun
    if last_word in PREPOSITIONS:
        return 'after_preposition'
    
    # After adjective → expect noun
    if last_word in COMMON_ADJECTIVES:
        return 'after_adjective'
    
    # After "to" → expect verb
    if last_word == 'to' and len(words) > 1:
        return 'after_to'
    
    return 'general'

def filter_by_grammar(predictions, context):
    """Filter predictions based on grammar rules"""
    filtered = []
    
    for word, prob in predictions:
        score = prob
        word_lower = word.lower()
        
        # Grammar-based scoring
        if context == 'after_article':
            if word_lower in COMMON_NOUNS:
                score *= 2.0
            elif word_lower in COMMON_ADJECTIVES:
                score *= 1.5
            else:
                score *= 0.5
        
        elif context == 'after_auxiliary':
            if word_lower in COMMON_VERBS:
                score *= 2.0
            else:
                score *= 0.4
        
        elif context == 'after_preposition':
            if word_lower in ARTICLES:
                score *= 1.8
            elif word_lower in COMMON_NOUNS:
                score *= 1.5
            else:
                score *= 0.6
        
        elif context == 'after_adjective':
            if word_lower in COMMON_NOUNS:
                score *= 2.0
            else:
                score *= 0.5
        
        elif context == 'after_to':
            if word_lower in COMMON_VERBS and not word_lower.endswith('ing'):
                score *= 2.0
            else:
                score *= 0.3
        
        # Penalize short words
        if len(word) <= 2 and word_lower not in {'to', 'in', 'on', 'at', 'is', 'it', 'be', 'do', 'go', 'an', 'as', 'if', 'or'}:
            score *= 0.3
        
        # Penalize punctuation in middle of sentence
        if word in {',', ';', ':'}:
            score *= 0.5
        
        filtered.append((word, score))
    
    # Re-normalize
    filtered.sort(key=lambda x: x[1], reverse=True)
    total = sum(s for _, s in filtered[:10])
    if total > 0:
        filtered = [(w, s/total) for w, s in filtered[:10]]
    
    return filtered

def predict_next_word_smart(text, temperature=0.5):
    """Predict next word with context awareness"""
    try:
        # Use last 15 words for context
        words = text.strip().split()
        context_text = ' '.join(words[-15:]) if len(words) > 15 else text
        
        token_list = tokenizer.texts_to_sequences([context_text.lower()])[0]
        
        if len(token_list) == 0:
            return []
        
        token_list = pad_sequences([token_list], maxlen=max_sequence_len, padding='pre')
        
        # Get predictions
        predicted_probs = model.predict(token_list, verbose=0)[0]
        
        # Apply temperature
        predicted_probs = np.log(predicted_probs + 1e-10) / temperature
        predicted_probs = np.exp(predicted_probs)
        predicted_probs = predicted_probs / np.sum(predicted_probs)
        
        # Get top 30 candidates
        top_indices = np.argsort(predicted_probs)[-30:][::-1]
        
        candidates = []
        for idx in top_indices:
            if idx > 0 and idx in index_to_word:
                word = index_to_word[idx]
                prob = predicted_probs[idx]
                candidates.append((word, prob))
        
        # Filter by grammar
        grammar_context = get_grammar_context(text)
        filtered = filter_by_grammar(candidates, grammar_context)
        
        return filtered
    
    except Exception as e:
        return []

def complete_sentence(text, max_words=15, num_variations=3):
    """Generate multiple sentence completions"""
    completions = []
    
    for variation in range(num_variations):
        current_text = text.strip()
        generated_words = []
        temperature = 0.3 + (variation * 0.2)  # Different temperatures for diversity
        
        for step in range(max_words):
            if not should_continue_sentence(current_text):
                break
            
            predictions = predict_next_word_smart(current_text, temperature=temperature)
            
            if not predictions:
                break
            
            # Select word (first for variation 1, second for variation 2, etc.)
            word_index = min(variation, len(predictions) - 1)
            next_word = predictions[word_index][0]
            
            # Check for sentence enders
            if next_word in SENTENCE_ENDERS:
                generated_words.append(next_word)
                break
            
            generated_words.append(next_word)
            current_text = current_text + " " + next_word
            
            # Stop if sentence is complete enough
            if len(generated_words) >= 5:
                words = current_text.lower().split()
                last_word = words[-1] if words else ""
                
                # Natural stopping points
                if last_word in COMMON_NOUNS and len(generated_words) >= 7:
                    if np.random.random() < 0.3:  # 30% chance to stop
                        generated_words.append('.')
                        break
        
        # Add period if missing
        if generated_words and generated_words[-1] not in SENTENCE_ENDERS:
            generated_words.append('.')
        
        completion = ' '.join(generated_words)
        completions.append(completion)
    
    return completions

# ========== UI ==========

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    num_completions = st.slider("Number of completions", 1, 5, 3)
    max_words = st.slider("Maximum words to generate", 5, 20, 12)
    
    st.markdown("---")
    st.header("📊 Model Stats")
    st.metric("Vocabulary", f"{len(tokenizer.word_index):,}")
    st.metric("Model Parameters", f"{model.count_params():,}")
    
    st.markdown("---")
    st.header("💡 How to Use")
    st.markdown("""
    1. **Type a partial sentence**
    2. **Click 'Complete Sentence'**
    3. **Get multiple AI completions**
    4. **Click any completion to use it**
    
    **Best Results:**
    - Start with 3-5 words
    - Use proper grammar
    - Be specific with context
    """)
    
    st.markdown("---")
    st.header("✨ Features")
    st.markdown("""
    - 🎯 Context-aware predictions
    - 📚 Grammar rule enforcement
    - 🔄 Multiple variations
    - 🎨 Natural sentence flow
    - 🚀 Real-time generation
    """)

# Main area
col1, col2 = st.columns([4, 1])

with col1:
    user_input = st.text_input(
        "✍️ Start your sentence:",
        placeholder="e.g., I feel happy when...",
        help="Type the beginning of a sentence"
    )

with col2:
    st.write("")
    st.write("")
    generate_btn = st.button("🚀 Complete", type="primary", use_container_width=True)

# Quick examples
st.markdown("**Quick Start Examples:**")
ex_col1, ex_col2, ex_col3, ex_col4 = st.columns(4)

with ex_col1:
    if st.button("💭 'I think that'", use_container_width=True):
        user_input = "I think that"
        generate_btn = True

with ex_col2:
    if st.button("😊 'I feel happy'", use_container_width=True):
        user_input = "I feel happy"
        generate_btn = True

with ex_col3:
    if st.button("🌟 'The most important'", use_container_width=True):
        user_input = "The most important"
        generate_btn = True

with ex_col4:
    if st.button("🎯 'I want to'", use_container_width=True):
        user_input = "I want to"
        generate_btn = True

# Generation
if generate_btn and user_input:
    if len(user_input.strip().split()) < 2:
        st.warning("⚠️ Please enter at least 2-3 words for better completions!")
    else:
        with st.spinner("🧠 Generating intelligent completions..."):
            completions = complete_sentence(user_input, max_words=max_words, num_variations=num_completions)
        
        if completions:
            st.success(f"✨ Generated {len(completions)} completions!")
            st.markdown("---")
            
            for i, completion in enumerate(completions, 1):
                # Display completion
                st.markdown(f"""
                    <div class="sentence-box">
                        <div style="font-size:14px; opacity:0.7; margin-bottom:10px;">Option {i}</div>
                        <div>{user_input} <span class="word-highlight">{completion}</span></div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Action buttons
                col1, col2, col3 = st.columns([2, 2, 3])
                with col1:
                    if st.button(f"📋 Copy", key=f"copy_{i}", use_container_width=True):
                        st.code(f"{user_input} {completion}", language=None)
                with col2:
                    if st.button(f"➕ Continue", key=f"continue_{i}", use_container_width=True):
                        st.session_state.continue_text = f"{user_input} {completion}"
                        st.rerun()
                
                st.markdown("")
        else:
            st.error("❌ Could not generate completions. Try different input.")

elif generate_btn:
    st.warning("⚠️ Please enter some text first!")

# Continue feature
if 'continue_text' in st.session_state:
    st.markdown("---")
    st.info(f"**Continue from:** {st.session_state.continue_text}")
    if st.button("🔄 Generate more"):
        user_input = st.session_state.continue_text
        del st.session_state.continue_text
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; opacity: 0.7;'>
    <p>🚀 <b>AI Sentence Completion Engine</b> • Powered by LSTM Neural Networks</p>
    <p>Uses advanced grammar rules and context awareness for natural text generation</p>
</div>
""", unsafe_allow_html=True)