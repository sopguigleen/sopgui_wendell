import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuration de la page
st.set_page_config(
    page_title="SOPGUI - Prédicteur de Viralité",
    page_icon="🌟",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com',
        'Report a bug': "https://github.com",
        'About': "ViralIQ v1.0 - Prédiction IA de contenu viral"
    }
)

# Styles CSS personnalisés
st.markdown("""
<style>
    * {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .main-header {
        text-align: center;
        color: #FF6B6B;
        font-weight: 700;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 12px;
        color: white;
        text-align: center;
        font-weight: 600;
    }
    
    .viral-success {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        border-left: 5px solid #f5576c;
    }
    
    .non-viral {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        border-left: 5px solid #00f2fe;
    }
    
    .stTabs [data-baseweb="tab-list"] button {
        font-weight: 600;
        font-size: 1.05rem;
    }
    
    .info-box {
        background: #f0f4ff;
        border-left: 4px solid #667eea;
        padding: 15px;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .feature-section {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin: 15px 0;
    }
</style>
""", unsafe_allow_html=True)

# Header personnalisé
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown('<div class="main-header">🌟 SOPGUI WENDELL</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Prédicteur de Contenu Viral</div>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
    <strong>✨ À propos :</strong> SOPGUI WENDELL utilise un modèle <strong>Random Forest optimisé</strong> pour prédire la viralité 
    d'un post en analysant ses caractéristiques (plateforme, type de contenu, engagement, sentiment, etc.).
</div>
""", unsafe_allow_html=True)

# 1. Charger le modèle et les colonnes
try:
    model = joblib.load('rf_model.pkl')
    model_columns = joblib.load('feature_columns.pkl')
except FileNotFoundError:
    st.error("❌ Les fichiers du modèle (rf_model.pkl, feature_columns.pkl) sont introuvables !")
    st.stop()

# 2. Disposition avec colonnes pour l'interface
left_col, right_col = st.columns([2, 3], gap="large")

# Section gauche : Paramètres
with left_col:
    st.markdown("### ⚙️ Configuration du Post")
    
    with st.container():
        st.markdown('<div class="feature-section">', unsafe_allow_html=True)
        
        platform = st.selectbox('📱 Plateforme', ('Instagram', 'YouTube Shorts', 'X', 'TikTok'), key='platform')
        content_type = st.selectbox('📸 Type de contenu', ('text', 'carousel', 'video', 'image'), key='ctype')
        topic = st.selectbox('🏷️ Sujet', ('Sports', 'Technology', 'Politics', 'Education', 'Lifestyle', 'Entertainment'), key='topic')
        language = st.selectbox('🌍 Langue', ('en', 'es', 'fr', 'hi', 'ur'), key='lang')
        region = st.selectbox('📍 Région', ('US', 'UK', 'India', 'Pakistan', 'Brazil'), key='region')
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with st.container():
        st.markdown('<div class="feature-section">', unsafe_allow_html=True)
        st.markdown("#### 📊 Métriques d'engagement")
        
        col_a, col_b = st.columns(2)
        with col_a:
            views = st.number_input('Vues', min_value=0, value=10000, step=1000)
            likes = st.number_input('J\'aimes', min_value=0, value=500, step=100)
        with col_b:
            comments = st.number_input('Commentaires', min_value=0, value=50, step=10)
            shares = st.number_input('Partages', min_value=0, value=20, step=5)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with st.container():
        st.markdown('<div class="feature-section">', unsafe_allow_html=True)
        st.markdown("#### 💡 Indicateurs avancés")
        
        engagement_rate = st.slider('Taux d\'engagement (%)', 0.0, 2.0, 0.05, step=0.01)
        sentiment_score = st.slider('Score de sentiment', -1.0, 1.0, 0.0, step=0.1)
        
        st.markdown('</div>', unsafe_allow_html=True)

# Section droite : Résultats
with right_col:
    st.markdown("### 🎯 Résultat de la Prédiction")
    
    # Préparation des données
    input_data = {
        'platform': platform,
        'content_type': content_type,
        'topic': topic,
        'language': language,
        'region': region,
        'views': views,
        'likes': likes,
        'comments': comments,
        'shares': shares,
        'engagement_rate': engagement_rate,
        'sentiment_score': sentiment_score
    }
    
    input_df = pd.DataFrame(input_data, index=[0])
    
    # Prétraitement
    def preprocess_input(df, columns):
        df = pd.get_dummies(df, columns=['platform', 'content_type', 'topic', 'language', 'region'], drop_first=True)
        for col in columns:
            if col not in df.columns:
                df[col] = 0
        df = df[columns]
        return df
    
    processed_input = preprocess_input(input_df, model_columns)
    
    # Prédiction
    prediction = model.predict(processed_input)
    prediction_proba = model.predict_proba(processed_input)
    
    # Affichage des résultats avec animation
    if prediction[0] == 1:
        st.markdown("""
        <div class="feature-section viral-success">
            <div style="font-size: 2rem; margin-bottom: 10px;">🚀 CONTENU VIRAL</div>
            <div style="font-size: 1.1rem;">Ce post a de fortes chances de devenir viral !</div>
        </div>
        """, unsafe_allow_html=True)
        st.balloons()
    else:
        st.markdown("""
        <div class="feature-section non-viral">
            <div style="font-size: 2rem; margin-bottom: 10px;">📊 NON-VIRAL</div>
            <div style="font-size: 1.1rem;">Ce post ne semble pas destiné à devenir viral pour le moment.</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Métriques
    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric(
            "Probabilité Viral",
            f"{prediction_proba[0][1]*100:.1f}%",
            delta=f"{(prediction_proba[0][1]*100)-50:.1f}%" if prediction[0] == 1 else None
        )
    with metric_col2:
        st.metric(
            "Probabilité Non-Viral",
            f"{prediction_proba[0][0]*100:.1f}%",
            delta=f"{(prediction_proba[0][0]*100)-50:.1f}%" if prediction[0] == 0 else None
        )
    
    # Barre de progression
    st.markdown("#### Confiance de la Prédiction")
    confidence = max(prediction_proba[0]) * 100
    st.progress(confidence / 100, text=f"{confidence:.1f}% de confiance")

# Section inférieure : Détails et analyse
st.markdown("---")
st.markdown("### 📋 Détails de l'Analyse")

tab1, tab2, tab3 = st.tabs(["📥 Données d'entrée", "🔍 Analyse détaillée", "💾 Export"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Paramètres Catégoriels")
        cat_data = pd.DataFrame({
            'Paramètre': ['Plateforme', 'Type de contenu', 'Sujet', 'Langue', 'Région'],
            'Valeur': [platform, content_type, topic, language, region]
        })
        st.table(cat_data)
    
    with col2:
        st.markdown("#### Métriques Numériques")
        num_data = pd.DataFrame({
            'Métrique': ['Vues', 'J\'aimes', 'Commentaires', 'Partages', 'Taux d\'engagement', 'Sentiment'],
            'Valeur': [views, likes, comments, shares, f"{engagement_rate:.2f}%", f"{sentiment_score:.2f}"]
        })
        st.table(num_data)

with tab2:
    st.markdown("#### 🎯 Classement par Importance")
    
    # Feature importance (simulé - à adapter selon votre modèle)
    try:
        importances = model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': model_columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False).head(10)
        
        st.bar_chart(feature_importance_df.set_index('Feature'))
    except:
        st.info("📊 Les informations sur l'importance des variables sont disponibles après l'entraînement du modèle.")
    
    st.markdown("""
    <div class="info-box">
        <strong>📌 Note :</strong> Le modèle analyse 11 variables pour déterminer la probabilité de viralité. 
        Les principales variables sont l'engagement, la plateforme et le type de contenu.
    </div>
    """, unsafe_allow_html=True)

with tab3:
    csv = input_df.to_csv(index=False)
    st.download_button(
        label="💾 Télécharger les paramètres (CSV)",
        data=csv,
        file_name="viral_parameters.csv",
        mime="text/csv"
    )
    
    st.markdown("**Prédiction actuelle :** " + ("✅ VIRAL" if prediction[0] == 1 else "❌ NON-VIRAL"))

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.9rem;">
    <p>🌟 <strong>ViralIQ v1.0</strong> | Powered by Random Forest ML</p>
    <p>SOPGUI WENDELL © 2026 - Tous droits réservés</p>
</div>
""", unsafe_allow_html=True)