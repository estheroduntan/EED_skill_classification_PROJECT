from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
import pandas as pd
import joblib
import os
from werkzeug.utils import secure_filename
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'
app.config['UPLOAD_FOLDER'] = 'data/uploads'
app.config['DATA_FILE'] = 'data/student_data.csv'
app.config['ALLOWED_EXTENSIONS'] = {'csv'}

# Load the trained model and encoders
model = joblib.load('models/skill_recommendation_model.pkl')
label_encoders = joblib.load('models/label_encoders.pkl')
target_encoder = joblib.load('models/target_encoder.pkl')

# Features used in the model
features = ['gender', 'prior_traning', 'work_preference', 'skill_interest', 'physical_ability', 'age']
target = 'target_skill'

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def initialize_data_file():
    """Create data file with headers if it doesn't exist"""
    if not os.path.exists(app.config['DATA_FILE']):
        columns = ['timestamp', 'matric_no'] + features + ['recommended_skill', 'recommendation_confidence']
        pd.DataFrame(columns=columns).to_csv(app.config['DATA_FILE'], index=False)

def save_student_data(matric_no, user_profile, recommendation):
    """Save student data to CSV"""
    try:
        # Prepare data row
        new_row = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'matric_no': matric_no,
            **user_profile,
            'recommended_skill': recommendation['top_recommendation'],
            'recommendation_confidence': recommendation['alternative_recommendations'][0]['probability']
        }
        
        # Append to CSV
        df = pd.read_csv(app.config['DATA_FILE'])
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(app.config['DATA_FILE'], index=False)
        return True
    except Exception as e:
        print(f"Error saving data: {e}")
        return False
    
def recommend_skill(user_profile):
    try:
        # Prepare user profile data
        user_data = {}
        for feature in features:
            if feature in label_encoders:
                # Convert input to string and handle unseen labels
                input_value = str(user_profile[feature])
                
                # If the label wasn't seen during training, use a default value
                if input_value not in label_encoders[feature].classes_:
                    print(f"Warning: Unseen label '{input_value}' for feature '{feature}'")
                    # Use the most common class as default (first class in the encoder)
                    default_value = label_encoders[feature].classes_[0]
                    user_data[feature] = label_encoders[feature].transform([default_value])[0]
                else:
                    user_data[feature] = label_encoders[feature].transform([input_value])[0]
            else:
                # Handle numerical features
                user_data[feature] = user_profile[feature]
        
        # Convert to DataFrame
        user_df = pd.DataFrame([user_data])
        
        # Make prediction
        prediction = model.predict(user_df)
        predicted_skill = target_encoder.inverse_transform(prediction)[0]
        
        # Get probabilities
        probas = model.predict_proba(user_df)[0]
        top3_indices = probas.argsort()[-3:][::-1]
        top3_skills = target_encoder.inverse_transform(top3_indices)
        top3_probs = probas[top3_indices]
        
        recommendations = []
        for skill, prob in zip(top3_skills, top3_probs):
            recommendations.append({
                'skill': skill,
                'probability': f"{prob*100:.1f}%"
            })
        
        return {
            'top_recommendation': predicted_skill,
            'alternative_recommendations': recommendations
        }
    except Exception as e:
        print(f"Detailed error in recommendation: {str(e)}")
        return None
# def recommend_skill(user_profile):
#     try:
#         # Prepare user profile data
#         user_data = {}
#         for feature in features:
#             if feature in label_encoders:
#                 user_data[feature] = label_encoders[feature].transform([str(user_profile[feature])])[0]
#             else:
#                 user_data[feature] = user_profile[feature]
        
#         # Convert to DataFrame
#         user_df = pd.DataFrame([user_data])
        
#         # Make prediction
#         prediction = model.predict(user_df)
#         predicted_skill = target_encoder.inverse_transform(prediction)[0]
        
#         # Get top 3 recommendations with probabilities
#         probas = model.predict_proba(user_df)[0]
#         top3_indices = probas.argsort()[-3:][::-1]
#         top3_skills = target_encoder.inverse_transform(top3_indices)
#         top3_probs = probas[top3_indices]
        
#         recommendations = []
#         for skill, prob in zip(top3_skills, top3_probs):
#             recommendations.append({
#                 'skill': skill,
#                 'probability': f"{prob*100:.1f}%"
#             })
        
#         return {
#             'top_recommendation': predicted_skill,
#             'alternative_recommendations': recommendations
#         }
#     except Exception as e:
#         print(f"Error in recommendation: {e}")
#         return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/add_student', methods=['GET', 'POST'])
def add_student():
    if request.method == 'POST':
        matric_no = request.form['matric_no']
        user_profile = {
            'gender': request.form['gender'],
            'prior_traning': request.form['prior_traning'],
            'work_preference': request.form['work_preference'],
            'skill_interest': request.form['skill_interest'],
            'physical_ability': int(request.form['physical_ability']),
            'age': int(request.form['age'])
        }
        print(user_profile)
        recommendation = recommend_skill(user_profile)
        if recommendation:
            # Save to database
            if save_student_data(matric_no, user_profile, recommendation):
                flash('Student data and recommendation saved successfully!', 'success')
            else:
                flash('Error saving student data.', 'error')
            
            return render_template('add_student.html', 
                                recommendation=recommendation,
                                user_profile=user_profile,
                                matric_no=matric_no)
        else:
            flash('Error generating recommendation. Please check your inputs.', 'error')
    
    return render_template('add_student.html')

@app.route('/bulk_upload', methods=['GET', 'POST'])
def bulk_upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No selected file', 'error')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                # Try different encodings
                try:
                    data = pd.read_csv(filepath, encoding='utf-8')
                except UnicodeDecodeError:
                    try:
                        data = pd.read_csv(filepath, encoding='latin-1')
                    except:
                        data = pd.read_csv(filepath, encoding='iso-8859-1')
                
                # Debug output
                print("File loaded successfully")
                print("Columns:", data.columns.tolist())
                print("Shape:", data.shape)
                print("First 3 rows:", data.head(3).to_dict('records'))
                
                required_columns = ['matric_no'] + features
                missing_columns = [col for col in required_columns if col not in data.columns]
                
                if missing_columns:
                    flash(f"Missing required columns: {', '.join(missing_columns)}", 'error')
                    return redirect(request.url)
                
                saved_count = 0
                total_rows = len(data)
                
                for index, row in data.iterrows():
                    try:
                        # Handle missing values
                        if row.isnull().any():
                            print(f"Skipping row {index} due to missing values")
                            continue
                        
                        user_profile = {
                            'gender': str(row['gender']).strip(),
                            'prior_traning': str(row['prior_traning']).strip(),
                            'work_preference': str(row['work_preference']).strip(),
                            'skill_interest': str(row['skill_interest']).strip(),
                            'physical_ability': int(float(row['physical_ability'])),
                            'age': int(float(row['age']))
                        }
                        
                        print(f"Processing row {index}: {user_profile}")  # DEBUG
                        
                        recommendation = recommend_skill(user_profile)
                        if recommendation:
                            if save_student_data(row['matric_no'], user_profile, recommendation):
                                saved_count += 1
                                print(f"Successfully saved row {index}")
                        else:
                            print(f"Failed to get recommendation for row {index}")
                            
                    except Exception as e:
                        print(f"Error processing row {index}: {str(e)}")
                        continue
                
                flash(f"Successfully processed {saved_count} out of {total_rows} student records!", 'success')
                return redirect(url_for('view_data'))
            
            except Exception as e:
                flash(f"Error processing file: {str(e)}", 'error')
                print(f"Detailed error: {traceback.format_exc()}")  # Add import traceback
                return redirect(request.url)
    
    return render_template('bulk_upload.html')
    
@app.route('/view_data')
def view_data():
    try:
        if not os.path.exists(app.config['DATA_FILE']):
            initialize_data_file()
        
        df = pd.read_csv(app.config['DATA_FILE'])
        records = df.to_dict('records')
        return render_template('view_data.html', records=records)
    except Exception as e:
        flash(f"Error loading data: {str(e)}", 'error')
        return redirect(url_for('index'))

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('models', exist_ok=True)
    initialize_data_file()
    
    app.run(debug=True)