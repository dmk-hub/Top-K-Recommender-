import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
import time
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# Page Configuration
# =============================================================================
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# MovieRecommender Class
# =============================================================================
class MovieRecommender:
    def __init__(self, model_path=None):
        self.model = None
        self.movies_df = None
        self.global_mean = 3.5
        
    def predict_rating(self, user_id, movie_id):
        try:
            if self.model is not None:
                pred = self.model.predict(user_id, movie_id)
                return pred.est
            return self.global_mean
        except:
            return self.global_mean
    
    def recommend(self, user_id, n=10):
        if self.movies_df is None:
            return pd.DataFrame()
        
        all_movies = self.movies_df.index.tolist()
        predictions = []
        
        for movie_id in all_movies[:500]:
            pred = self.predict_rating(user_id, movie_id)
            predictions.append((movie_id, pred))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_n = predictions[:n]
        
        results = []
        for movie_id, score in top_n:
            if movie_id in self.movies_df.index:
                movie_info = self.movies_df.loc[movie_id]
                results.append({
                    'MovieID': movie_id,
                    'Title': movie_info['Title'],
                    'Genres': movie_info['Genres'],
                    'Predicted_Rating': round(score, 2)
                })
        
        return pd.DataFrame(results)

# =============================================================================
# Path Configuration
# =============================================================================
PROJECT_PATH = os.getcwd()
MODEL_PATH = os.path.join(PROJECT_PATH, "models")
ARTIFACT_PATH = os.path.join(PROJECT_PATH, "artifacts")

if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "models"
    ARTIFACT_PATH = "artifacts"

# =============================================================================
# Load Models
# =============================================================================
@st.cache_resource
def load_models():
    try:
        models_loaded = {
            'model': None,
            'movies_df': None,
            'global_stats': {},
            'status': 'loading'
        }

        model_file = os.path.join(MODEL_PATH, 'best_model.pkl')
        if os.path.exists(model_file):
            try:
                model_data = joblib.load(model_file)
            except:
                with open(model_file, 'rb') as f:
                    model_data = pickle.load(f)

            if hasattr(model_data, 'model'):
                models_loaded['model'] = model_data.model
            else:
                models_loaded['model'] = model_data

        movies_file = os.path.join(ARTIFACT_PATH, 'processed_data.csv')
        if os.path.exists(movies_file):
            movies_df = pd.read_csv(movies_file)
            movies_df = movies_df[['MovieID', 'Title', 'Genres']].drop_duplicates('MovieID')
            movies_df = movies_df.set_index('MovieID')
            models_loaded['movies_df'] = movies_df

        stats_file = os.path.join(MODEL_PATH, 'global_stats.pkl')
        if os.path.exists(stats_file):
            models_loaded['global_stats'] = joblib.load(stats_file)

        models_loaded['status'] = 'loaded' if models_loaded['model'] is not None else 'no_model'
        return models_loaded

    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return {'model': None, 'movies_df': None, 'global_stats': {}, 'status': 'error'}

@st.cache_data
def load_sample_data():
    try:
        data_file = os.path.join(ARTIFACT_PATH, 'processed_data.csv')
        if os.path.exists(data_file):
            df = pd.read_csv(data_file)
            if len(df) > 100000:
                df = df.sample(n=100000, random_state=42)
            return df
        return None
    except:
        return None

# =============================================================================
# Initialize Session State
# =============================================================================
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
    st.session_state.model = None
    st.session_state.movies_df = None
    st.session_state.global_stats = {}
    st.session_state.sample_data = None
    st.session_state.recommendations = None
    st.session_state.current_user = 1
    st.session_state.n_recommendations = 10

if not st.session_state.model_loaded:
    with st.spinner("Loading recommendation models..."):
        models = load_models()
        if models['status'] == 'loaded':
            st.session_state.model_loaded = True
            st.session_state.model = models['model']
            st.session_state.movies_df = models['movies_df']
            st.session_state.global_stats = models['global_stats']
            st.session_state.sample_data = load_sample_data()

# =============================================================================
# Helper Functions
# =============================================================================
def predict_rating(user_id, movie_id):
    try:
        if st.session_state.model is not None:
            pred = st.session_state.model.predict(user_id, movie_id)
            return pred.est
        return 3.5
    except:
        return 3.5

def get_movie_info(movie_id):
    if st.session_state.movies_df is not None and movie_id in st.session_state.movies_df.index:
        movie = st.session_state.movies_df.loc[movie_id]
        return movie['Title'], movie['Genres']
    return f"Movie {movie_id}", "Unknown"

def get_user_history(user_id, limit=10):
    if st.session_state.sample_data is not None:
        user_data = st.session_state.sample_data[
            st.session_state.sample_data['UserID'] == user_id
        ].sort_values('Rating', ascending=False)
        return user_data.head(limit)
    return pd.DataFrame()

# =============================================================================
# Sidebar Navigation
# =============================================================================
with st.sidebar:
    st.title("Movie Recommender")
    st.markdown("---")
    
    page = st.radio(
        "Navigate",
        ["Home", "Get Recommendations", "Explore Data", "About"]
    )
    
    st.markdown("---")
    
    if st.session_state.model_loaded:
        st.success("Models loaded")
        if st.session_state.movies_df is not None:
            st.info(f"{len(st.session_state.movies_df)} movies available")
    else:
        st.warning("Models not loaded")
    
    st.markdown("---")
    st.markdown("MovieLens-1M Dataset")
    st.markdown("ML project")

# =============================================================================
# Home Page
# =============================================================================
if page == "Home":
    st.title("Movie Recommendation System")
    st.markdown("Discover your next favorite movie")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Movies", "3,706")
    with col2:
        st.metric("Users", "6,040")
    with col3:
        st.metric("Ratings", "1M+")
    with col4:
        st.metric("Best RMSE", "0.8545")
    
    st.markdown("---")
    
    st.markdown("""
    ### How it works
    
    1. **Enter User ID** (1-6040)
    2. **Choose number of recommendations**
    3. **Get personalized movie suggestions**
    4. **Explore and discover**
    """)
    
    st.markdown("---")
    
    if st.session_state.sample_data is not None:
        st.subheader("Popular Movies")
        popular = st.session_state.sample_data.groupby('Title').agg({
            'Rating': ['count', 'mean']
        }).reset_index()
        popular.columns = ['Title', 'Rating Count', 'Avg Rating']
        popular = popular.sort_values('Rating Count', ascending=False).head(5)
        
        for _, row in popular.iterrows():
            st.write(f"**{row['Title'][:50]}**")
            st.write(f"⭐ {row['Avg Rating']:.1f} | {row['Rating Count']:,} ratings")
            st.write("---")

# =============================================================================
# Get Recommendations Page
# =============================================================================
elif page == "Get Recommendations":
    st.title("Get Personalized Recommendations")
    
    if not st.session_state.model_loaded:
        st.warning("Models not loaded. Please check the setup.")
        st.stop()
    
    col1, col2 = st.columns(2)
    
    with col1:
        user_id = st.number_input(
            "User ID (1-6040)",
            min_value=1,
            max_value=6040,
            value=st.session_state.current_user,
            step=1
        )
        st.session_state.current_user = user_id
    
    with col2:
        n_recs = st.slider(
            "Number of recommendations",
            min_value=5,
            max_value=20,
            value=st.session_state.n_recommendations,
            step=5
        )
        st.session_state.n_recommendations = n_recs
    
    with st.expander("View User Rating History"):
        user_history = get_user_history(user_id)
        if len(user_history) > 0:
            st.write(f"User {user_id} has rated {len(user_history)} movies")
            st.write(f"Average rating: {user_history['Rating'].mean():.2f}")
            
            st.write("Top rated movies:")
            for _, row in user_history.head(5).iterrows():
                st.write(f"- {row['Title']} ⭐ {row['Rating']}")
        else:
            st.info(f"No rating history for User {user_id}")
    
    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Finding movies for you..."):
            try:
                if st.session_state.sample_data is not None:
                    user_rated = st.session_state.sample_data[
                        st.session_state.sample_data['UserID'] == user_id
                    ]['MovieID'].tolist()
                else:
                    user_rated = []
                
                if st.session_state.movies_df is not None:
                    all_movies = st.session_state.movies_df.index.tolist()
                    candidates = [m for m in all_movies if m not in user_rated]
                    
                    if len(candidates) > 500:
                        candidates = candidates[:500]
                    
                    predictions = []
                    progress_bar = st.progress(0)
                    
                    for i, movie_id in enumerate(candidates):
                        pred_score = predict_rating(user_id, movie_id)
                        predictions.append((movie_id, pred_score))
                        
                        if i % 50 == 0:
                            progress = int(100 * i / len(candidates))
                            progress_bar.progress(progress)
                    
                    predictions.sort(key=lambda x: x[1], reverse=True)
                    top_n = predictions[:n_recs]
                    
                    progress_bar.progress(100)
                    time.sleep(0.5)
                    progress_bar.empty()
                    
                    st.success(f"Found {len(top_n)} recommendations")
                    
                    for i, (movie_id, score) in enumerate(top_n, 1):
                        title, genres = get_movie_info(movie_id)
                        with st.container():
                            st.markdown(f"### {i}. {title}")
                            st.markdown(f"**Genres:** {genres}")
                            st.markdown(f"**Predicted Rating:** ⭐ {score:.2f}")
                            st.markdown("---")
                    
                    rec_data = []
                    for movie_id, score in top_n:
                        title, genres = get_movie_info(movie_id)
                        rec_data.append({
                            'Title': title,
                            'Genres': genres,
                            'Predicted Rating': round(score, 2)
                        })
                    st.session_state.recommendations = pd.DataFrame(rec_data)
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    if st.session_state.recommendations is not None:
        csv = st.session_state.recommendations.to_csv(index=False)
        st.download_button(
            "Download Recommendations",
            csv,
            f"recommendations_user_{user_id}.csv",
            "text/csv"
        )

# =============================================================================
# Explore Data Page
# =============================================================================
elif page == "Explore Data":
    st.title("Data Exploration")
    
    if st.session_state.sample_data is not None:
        df = st.session_state.sample_data
        
        tab1, tab2, tab3 = st.tabs(["Ratings", "Genres", "Users"])
        
        with tab1:
            st.subheader("Rating Distribution")
            rating_counts = df['Rating'].value_counts().sort_index()
            fig = px.bar(
                x=rating_counts.index,
                y=rating_counts.values,
                labels={'x': 'Rating', 'y': 'Count'},
                title='Distribution of Ratings'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Average Rating", f"{df['Rating'].mean():.2f}")
            col2.metric("Most Common", f"{df['Rating'].mode()[0]}")
            col3.metric("Total Ratings", f"{len(df):,}")
        
        with tab2:
            st.subheader("Genre Analysis")
            genres = df['Genres'].str.split('|').explode()
            genre_counts = genres.value_counts().head(10)
            fig = px.bar(
                x=genre_counts.values,
                y=genre_counts.index,
                orientation='h',
                title='Top 10 Genres',
                labels={'x': 'Number of Ratings', 'y': 'Genre'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("User Activity")
            user_counts = df.groupby('UserID').size()
            fig = px.histogram(
                user_counts,
                nbins=50,
                title='Ratings per User',
                labels={'value': 'Number of Ratings', 'count': 'Number of Users'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            col1.metric("Most Active", f"{user_counts.max():,} ratings")
            col2.metric("Average", f"{user_counts.mean():.0f} ratings")
    else:
        st.warning("Sample data not available")

# =============================================================================
# About Page
# =============================================================================
else:
    st.title("About the Project")
    st.markdown("""
    ### Movie Recommendation System
     
    ### Dataset: MovieLens-1M
    - 1,000,209 ratings
    - 6,040 users
    - 3,706 movies
    
    ### Best Model: SVD (Tuned)
    - RMSE: 0.8545
    - MAE: 0.6730
    - Precision@10: 0.68
    - Recall@10: 0.63
    
    ### Features
    - Personalized recommendations
    - Cold-start handling
    - Genre-based exploration
    - Data visualization
    
    ### Tech Stack
    - Python, Streamlit
    - scikit-learn, Surprise
    - Pandas, NumPy
    - Plotly
    """)

# =============================================================================
# Footer (có thể xoá nếu không muốn hiển thị)
# =============================================================================
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>Movie Recommendation System Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
