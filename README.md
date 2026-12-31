💧 AI-Powered Groundwater Depletion Prediction & Water Sustainability System

A simple website that predicts the groundwater level for a place in India and explains it in easy words.

You choose your state, district and place. The website shows:

the last water level
the predicted water level, with a likely range
the risk level
a graph of past years
tips to save water

You can predict the next reading, 2 readings ahead (about 6 months), or 1 year ahead.

The problem
Farmers and families need groundwater, but they cannot see how much is left.
People often find out too late that the water is going down.
Well readings exist, but they are large tables that are hard to read.

This project turns those readings into pictures, colours and simple words.

Pages in the website
Page	What it does
🏠 Home	Shows how to use the website
💧 Check My Water	Shows the water level, prediction, risk and tips for your place
🗺️ India Map	Shows wells across India, coloured by risk
🌱 Save Water	Explains the numbers and gives tips to save water
💬 Ask AquaGuard	A chatbot that answers simple questions
📊 Data and Models	Shows the data, model comparison and test results
Files
File	What it is
india_water_app.py	The full website: data, models, chatbot and pages
README.md	This guide
CGWB_India_filtered_GWLs_ref_sy_2000_2022.csv	The data. Download it from the link below
How to run it

Step 1. Install Python (tested with Python 3.11).

Step 2. Install the libraries:

bash
pip install streamlit pandas numpy scikit-learn altair

Step 3. Download the ZIP from the dataset page and unzip it.

Step 4. Put CGWB_India_filtered_GWLs_ref_sy_2000_2022.csv in the same folder as india_water_app.py. Do not rename it.

Step 5. Start the website:

bash
python -m streamlit run india_water_app.py

Step 6. Open http://localhost:8501 in your browser.

The first prediction can take about a minute, because the models are being trained.

The data
Detail	Value
Source	Central Ground Water Board (CGWB)
Years	2000 to 2022
Wells	2,759
Districts	365
States and territories	19
Readings	219,258
Missing readings	13.6%
Measured in	January, May, August and November

Columns we use: state, district, station name, village, tehsil, type of well, latitude, longitude and the water level for each season.

Remember: the water level is the depth below the ground. A bigger number means the water is deeper, which is worse.

How it predicts

1. Prepare the data. Put each well's readings in time order.

2. Make the inputs. The model looks only at past readings:

the current depth
how much it changed in recent seasons and years
the usual level in that season
the long-term average
the season of the year

3. Compare five methods.

Method	Simple meaning
Same as last reading	Guess that nothing changes
Same season last year	Guess the value from one year ago
Linear Regression	Adds up the inputs, each with its own weight
Random Forest	Takes the average answer of many decision trees
Gradient Boosting	Builds trees one by one, each fixing earlier mistakes

4. Test it fairly. We split the data by time, so the model never sees the future.

Step	Years	Examples
Learn	Before 2018	134,994
Choose the best method	2018 to 2019	16,761
Final test	2020 to 2022	18,139

5. Use the best method. The chosen method learns again from all the years and is used in the website.

Results

These are the results for predicting the next reading, tested on 2020 to 2022.

Method	Average error (MAE)	RMSE	R²
Random Forest (chosen)	1.13 m	1.78 m	0.835
Gradient Boosting	1.13 m	1.79 m	0.833
Linear Regression	1.17 m	1.86 m	0.820
Same season last year	1.50 m	2.51 m	0.672
Same as last reading	1.73 m	2.69 m	0.623
MAE is the average mistake. Smaller is better.
RMSE gives more weight to big mistakes. Smaller is better.
R² shows how well the predictions match the real values. Closer to 1 is better.

Random Forest's average error is 25% smaller than guessing the same season last year. Gradient Boosting was almost as good.

Likely range: we planned for it to hold 80% of the real values. In the test it held 84%.

What we found
Water is deepest in May, before the monsoon (8.02 m on average).
Water is nearest the ground in August, during the monsoon (4.48 m on average).
Punjab has the highest share of fast-falling wells, about 9% (among states with 20 or more wells).
The most useful input is the well's usual level in that season.
Risk levels

Risk is based on how fast the water fell over the last 10 years with data.

Risk	Meaning
🟢 Low	Water is steady or rising
🟡 Moderate	Falling 0.1 to 0.5 m a year
🟠 High	Falling 0.5 to 1 m a year
🔴 Critical	Falling more than 1 m a year

This is our own rule. It is not an official CGWB category.

The chatbot

The chatbot answers from the well data and prepared answers. It does not use ChatGPT or any paid service, and it does not need an API key.

You can ask:

"Water depth in Anantapur"
"Which districts have the deepest water?"
"How can I save water?"
"Explain my result" (after you check a place)
Limits
The data stops at 2022, so it does not show today's water level.
It does not use rainfall, pumping or soil data.
It works only for places that have a well in the data.
The data keeps only wells with long records, so some dried-up wells may be missing.
Do not use it alone to decide where to drill a borewell. Ask a groundwater expert.
Next steps
Add newer readings
Add rainfall data
Add Telugu, Hindi and other languages
Estimate the level for places without a well
Send phone alerts when the risk is high
Common problems
Problem	What to do
"Data file not found"	Put the CSV file in the same folder as the app, and check its name
"No module named streamlit"	Run the pip install command in Step 2 again
The first prediction is slow	Wait about a minute. It is faster after that
The page does not open	Go to http://localhost:8501
Tools used
Tool	Used for
Python	The programming language
Streamlit	Making the website
Pandas and NumPy	Reading and preparing the data
Scikit-learn	The prediction models
Altair	Charts and the map
Data credit

K. Satish Kumar and team (2025). Quality controlled, reliable groundwater level data with corresponding specific yield over India. figshare. https://doi.org/10.6084/m9.figshare.29293877.v3

Made by

Sruthi Aluvala
