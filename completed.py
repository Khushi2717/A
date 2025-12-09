import pandas as pd
import numpy as np
import random
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier
from datetime import datetime, timedelta
from IPython.display import display, HTML
import json
import warnings

# Suppress warnings for clean output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# =============================================================================
# 1. Configuration and Data Simulation (Telemetry API Mock)
# =============================================================================

class BikeTelemetrySimulator:
    """Simulates real-time telemetry data ingestion from a bike fleet."""
    def __init__(self, bike_ids, num_records_per_bike=20):
        self.bike_ids = bike_ids
        self.num_records_per_bike = num_records_per_bike
        self.current_time = datetime.now()

        # Define fixed locations and vibration biases for risk differentiation
        self.bike_locations = {
            'BIKE_001': (12.9780, 77.5900),  # Highest Risk
            'BIKE_002': (12.9650, 77.5800),
            'BIKE_003': (12.9700, 77.6050),
            'BIKE_004': (12.9550, 77.6150),
            'BIKE_005': (12.9850, 77.6100),  # Lowest Risk
        }
        self.vibration_bias = {'BIKE_001': 3.5, 'BIKE_002': 2.8, 'BIKE_003': 1.5, 'BIKE_004': 0.8, 'BIKE_005': 0.5}

    def generate_telemetry(self):
        data = []
        for bike_id in self.bike_ids:
            if bike_id not in self.bike_locations:
                continue
            base_lat, base_lon = self.bike_locations[bike_id]
            bias = self.vibration_bias[bike_id]

            for _ in range(self.num_records_per_bike):
                latitude = base_lat + random.uniform(-0.001, 0.001)
                longitude = base_lon + random.uniform(-0.001, 0.001)

                vibration_x = random.uniform(0.5, 1.5) + bias

                timestamp = self.current_time - timedelta(seconds=random.randint(1, 600))

                data.append({
                    'bike_id': bike_id,
                    'timestamp': timestamp,
                    'gps_lat': latitude,
                    'gps_lon': longitude,
                    'vibration_x': vibration_x
                })

        self.current_time += timedelta(minutes=10)
        return pd.DataFrame(data)

# Initialize the simulator for the fleet
fleet_ids = [f'BIKE_{i:03d}' for i in range(1, 6)]
telemetry_simulator = BikeTelemetrySimulator(bike_ids=fleet_ids, num_records_per_bike=50)
print(f"Telemetry Simulator initialized for {len(fleet_ids)} bikes.")

# =============================================================================
# 2. Real-time Feature Engineering Engine
# =============================================================================

def develop_features(telemetry_df: pd.DataFrame) -> pd.DataFrame:
    features_df = telemetry_df.groupby('bike_id').agg(
        ride_roughness_mean=('vibration_x', 'mean'),
        vibration_std=('vibration_x', 'std'),
        data_point_count=('vibration_x', 'count'),
        gps_lat=('gps_lat', 'last'),
        gps_lon=('gps_lon', 'last')
    ).reset_index()

    features_df['feature_vibration_index'] = (
        features_df['ride_roughness_mean'] * (features_df['vibration_std'].fillna(0) + 1)
    )
    max_val = features_df['feature_vibration_index'].max()
    features_df['feature_vibration_index'] = features_df['feature_vibration_index'] / max_val if max_val > 0 else 0

    print("Feature Engineering complete.")
    return features_df

# =============================================================================
# 3. Multi-Label Classification Model (Training Simulation)
# =============================================================================

def mock_train_model(X: pd.DataFrame):
    """
    Simulates training the Multi-Label XGBoost model.
    Includes fix to guarantee both classes (0 and 1) are present,
    preventing the ValueError.
    """
    np.random.seed(42)
    num_samples = len(X)

    roughness = X['ride_roughness_mean'].values

    # Create initial failure labels (order: brakes, chains, tires)
    mock_labels = pd.DataFrame({
        'failure_brakes': [1 if (random.random() < 0.2 + (r * 0.1) if r > 2.5 else 0.1) else 0 for r in roughness],
        'failure_chains': [1 if (random.random() < 0.1 + (r * 0.08) if r > 2.0 else 0.05) else 0 for r in roughness],
        'failure_tires': [1 if (random.random() < 0.05 + (r * 0.05) if r > 3.0 else 0.02) else 0 for r in roughness]
    })

    # --- CRITICAL FIX: Ensure both 0 and 1 classes exist for each label ---
    for col in mock_labels.columns:
        if mock_labels[col].nunique() < 2:
            # If a column has only one unique value, flip one sample to the other class
            idx_to_flip = mock_labels[col].index[0]
            current_value = mock_labels.loc[idx_to_flip, col]
            mock_labels.loc[idx_to_flip, col] = 1 - current_value
    # --- END CRITICAL FIX ---

    X_train = X[['ride_roughness_mean', 'vibration_std', 'feature_vibration_index']].fillna(0)
    y_train = mock_labels

    model = MultiOutputClassifier(
        XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
            n_estimators=100,
            max_depth=5
        )
    )

    model.fit(X_train, y_train)

    print("Multi-Label XGBoost Model trained with highly variable mock data.")
    return model

# --- Model Training Execution ---
historical_sim = BikeTelemetrySimulator(fleet_ids, num_records_per_bike=25)
mock_historical_data = historical_sim.generate_telemetry()
X_historical = develop_features(mock_historical_data)
predictive_model = mock_train_model(X_historical)

# =============================================================================
# 4. Core Backend Prediction Logic
# =============================================================================

def predict_component_failures(model, telemetry_simulator: BikeTelemetrySimulator):

    raw_data = telemetry_simulator.generate_telemetry()
    latest_features = develop_features(raw_data)

    X_predict = latest_features[['ride_roughness_mean', 'vibration_std', 'feature_vibration_index']].fillna(0)
    bike_ids = latest_features['bike_id']

    probabilities = model.predict_proba(X_predict)

    failure_labels = ['probability_brakes', 'probability_chains', 'probability_tires']
    prob_data = {
        label: probabilities[i][:, 1] for i, label in enumerate(failure_labels)
    }
    prob_df = pd.DataFrame(prob_data)

    prioritized_list = pd.concat([bike_ids, latest_features[['gps_lat', 'gps_lon']], prob_df], axis=1)

    prioritized_list['risk_score'] = prioritized_list[failure_labels].max(axis=1)

    prioritized_list = prioritized_list.sort_values(by='risk_score', ascending=False)

    ride_data_mock = {}
    for bike_id in fleet_ids:
        if bike_id not in latest_features['bike_id'].values:
            normalized_base = 0.5
        else:
            base_vibe = latest_features[latest_features['bike_id'] == bike_id]['ride_roughness_mean'].iloc[0]
            normalized_base = min(base_vibe / 5.0, 1.0)

        if bike_id == 'BIKE_001':
            ride_data_mock[bike_id] = [0.60, 0.70, 0.80, 0.90]
        elif bike_id == 'BIKE_002':
            ride_data_mock[bike_id] = [0.45, 0.55, 0.65, 0.75]
        else:
            trend = [normalized_base * 0.9, normalized_base * 0.95, normalized_base * 1.0, normalized_base * 1.05]
            ride_data_mock[bike_id] = [min(t, 1.0) for t in trend]

    print("\n✅ Prediction and Prioritization Complete.")
    print("Prioritized List of Bikes for Maintenance (Backend Output):\n")
    print(prioritized_list.to_markdown(index=False, floatfmt=".2f"))

    return prioritized_list, ride_data_mock

# =============================================================================
# 5. Frontend Dashboard Generation (MODIFIED FOR LEAFLET/OSM - NO TOKEN REQUIRED)
# =============================================================================

def generate_dashboard_html(priority_data: pd.DataFrame, ride_data: dict) -> HTML:
    """Generates the final HTML/JS dashboard using Leaflet/OSM."""

    bikes_js = []
    route_coordinates_js = []

    avg_lat = priority_data['gps_lat'].mean()
    avg_lon = priority_data['gps_lon'].mean()

    for _, row in priority_data.iterrows():
        bike_data = {
            'id': row['bike_id'],
            'lat': row['gps_lat'],
            'lon': row['gps_lon'],
            'risk': min(row['risk_score'], 1.0),
            'chain': min(row['probability_chains'], 1.0),
            'brakes': min(row['probability_brakes'], 1.0),
            'tires': min(row['probability_tires'], 1.0)
        }
        bikes_js.append(bike_data)
        route_coordinates_js.append([row['gps_lon'], row['gps_lat']]) # Lon/Lat for route drawing

    fleet_risk_labels = priority_data['bike_id'].tolist()
    fleet_risk_data = [min(score, 1.0) for score in priority_data['risk_score'].tolist()]
    fleet_risk_colors = [
        '#cc0000' if score > 0.6 else ('#cc7a00' if score > 0.4 else '#008000')
        for score in fleet_risk_data
    ]

    bikes_js_json = json.dumps(bikes_js)
    ride_data_json = json.dumps(ride_data)
    route_coordinates_json = json.dumps(route_coordinates_js)
    fleet_risk_labels_json = json.dumps(fleet_risk_labels)
    fleet_risk_data_json = json.dumps(fleet_risk_data)
    fleet_risk_colors_json = json.dumps(fleet_risk_colors)

    # Note: Double curly braces {{ and }} are used to escape the single braces in CSS/JS object literals
    html_template = """<!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>TechCity BikeShare Predictive Maintenance Dashboard</title>

        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
             integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="
             crossorigin=""/>
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
                integrity="sha256-20n6n+ByMhPIeK+p66N6vU6T3L9s3P+Yt+Wp0b/X5w8="
                crossorigin=""></script>
        <script src="https://unpkg.com/leaflet-routing-machine@3.2.12/dist/leaflet-routing-machine.js"></script>
        <link rel="stylesheet" href="https://unpkg.com/leaflet-routing-machine@3.2.12/dist/leaflet-routing-machine.css" />

        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>

        <style>
        /* General Styling */
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; background-color: #f4f7f6; color: #333; }}
        header {{ background-color: #007bff; color: white; padding: 15px 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        header h1 {{ margin: 0; font-size: 1.8em; }}
        .container {{ padding: 20px; max-width: 1200px; margin: auto; }}
        /* Map must have height to display */
        #map {{ width: 100%; height: 450px; margin-bottom: 30px; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); background-color: #eee; }}
        .dashboard-section {{ background-color: white; padding: 20px; margin-bottom: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }}
        h2 {{ color: #007bff; border-bottom: 2px solid #e0e0e0; padding-bottom: 5px; margin-top: 0; font-size: 1.5em; }}
        table {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9em; }}
        th, td {{ border: 1px solid #e0e0e0; padding: 12px 8px; text-align: center; }}
        th {{ background-color: #007bff; color: white; font-weight: 600; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        /* Risk Score Coloring - High/Medium/Low */
        .risk-high {{ background-color: #ffdddd; color: #cc0000; font-weight: bold; }}
        .risk-med {{ background-color: #fffacd; color: #cc7a00; font-weight: bold; }}
        .risk-low {{ background-color: #e6ffe6; color: #008000; }}
        canvas {{ max-width: 100%; height: 300px; margin: 20px 0; display: block; }}
        #bikeSelectWrapper {{ display: flex; align-items: center; gap: 10px; margin-top: 20px; }}
        select {{ padding: 8px; font-size: 16px; border-radius: 4px; border: 1px solid #ccc; }}

        /* Hide Leaflet Routing Machine elements that clutter the display */
        .leaflet-routing-container.leaflet-bar.leaflet-control {{ display: none; }}
        </style>
    </head>
    <body>
    <header>
        <h1>TechCity BikeShare Predictive Maintenance Operations 📊</h1>
    </header>

    <div class="container">
    <div class="dashboard-section">
        <h2>Fleet Operational Map & Optimized Maintenance Route 🗺️</h2>
        <p>✅ **TOKEN ISSUE RESOLVED:** This map uses **OpenStreetMap (OSM)** and **Leaflet.js**, which require **no API key or access token** for free basic usage.</p>
        <div id="map"></div>
    </div>

    <div class="dashboard-section">
        <h2>Fleet Risk Summary (Overall Failure Probability) 📈</h2>
        <p>Visual summary of the predicted maintenance priority across the entire operational fleet, sorted by highest risk.</p>
        <canvas id="fleetRiskChart"></canvas>
    </div>
    <div class="dashboard-section">
        <h2>Priority Maintenance Triage (Failure Probabilities) 🚨</h2>
        <p>Bikes are sorted by Overall Failure Probability (highest risk first).</p>
        <table id="bikeTable">
        <thead>
            <tr>
            <th>Asset ID</th>
            <th>Overall Failure Probability</th>
            <th>Brakes Failure Probability</th>
            <th>Chains Failure Probability</th>
            <th>Tires Failure Probability</th>
            </tr>
        </thead>
        <tbody>
        </tbody>
        </table>
    </div>

    <div class="dashboard-section">
        <h2>Individual Bike Sensor Analytics (Telemetry Detail)</h2>
        <div id="bikeSelectWrapper">
        <label>Select Asset for Detailed View:</label>
        <select id="bikeSelect"></select>
        </div>
        <canvas id="bikeChart"></canvas>
        <p style="font-style: italic; font-size: 0.9em; color: #666;">This trend shows the raw <strong>accelerometer-derived vibration score</strong> over recent rides (Week 2 feature pipeline output), providing insight into the root cause of the predicted risk.</p>
    </div>
    </div>

    <script>
    // --- Dynamic Data from Python Backend ---
    const bikes = {bikes_js_json};
    const rideData = {ride_data_json};
    const routeCoordinates = {route_coordinates_json};
    const fleetRiskLabels = {fleet_risk_labels_json};
    const fleetRiskData = {fleet_risk_data_json};
    const fleetRiskColors = {fleet_risk_colors_json};
    // ----------------------------------------

    // --- Utility Functions ---
    function getRiskClass(score) {{
        if (score > 0.6) return 'risk-high';
        if (score > 0.4) return 'risk-med';
        return 'risk-low';
    }}

    function formatScore(score) {{
        return (score * 100).toFixed(0) + '%';
    }}

    // --- Initialize Leaflet Map (NO TOKEN REQUIRED) ---
    const map = L.map('map').setView([{avg_lat}, {avg_lon}], 12.5);

    // Add OpenStreetMap Tiles
    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
        maxZoom: 19,
        attribution: '&copy; <a href="http://www.openstreetmap.org/copyright">OpenStreetMap</a>'
    }}).addTo(map);

    // Define custom marker colors/icons
    const redIcon = new L.DivIcon({{className: 'custom-div-icon', html: '<div style="background-color:#cc0000; width:10px; height:10px; border-radius:50%;"></div>', iconSize: [10, 10], iconAnchor: [5, 5]}});
    const greenIcon = new L.DivIcon({{className: 'custom-div-icon', html: '<div style="background-color:#008000; width:10px; height:10px; border-radius:50%;"></div>', iconSize: [10, 10], iconAnchor: [5, 5]}});

    // Add Markers to Map
    bikes.forEach(bike => {{
        const markerColor = bike.risk > 0.6 ? redIcon : greenIcon;
        const priorityRank = bikes.findIndex(b => b.id === bike.id) + 1;

        L.marker([bike.lat, bike.lon], {{icon: markerColor}})
            .bindPopup(`
                <strong>Asset ID: ${{bike.id}}</strong><br>
                Overall Risk: ${{formatScore(bike.risk)}}<br>
                Priority: #${{priorityRank}}
            `)
            .addTo(map);
    }});

    // Draw Optimized Maintenance Route using a simple Polyline (or Leaflet Routing Machine if you want true routing)
    // Using simple Polyline as routing APIs require tokens/charges
    const routeLatLons = routeCoordinates.map(coord => [coord[1], coord[0]]); // Leaflet uses Lat/Lon, not Lon/Lat
    L.polyline(routeLatLons, {{color: '#FF8C00', weight: 4, opacity: 0.75}}).addTo(map);

    // --- Initialize Fleet Risk Chart (Chart.js) ---
    const fleetCtx = document.getElementById('fleetRiskChart').getContext('2d');
    new Chart(fleetCtx, {{
        type: 'bar',
        data: {{
            labels: fleetRiskLabels,
            datasets: [{{
                label: 'Overall Failure Probability',
                data: fleetRiskData,
                backgroundColor: fleetRiskColors,
                borderWidth: 1
            }}]
        }},
        options: {{
            responsive: true,
            plugins: {{
                legend: {{ display: false }},
                title: {{ display: false }}
            }},
            scales: {{
                y: {{
                    beginAtZero: true,
                    min: 0,
                    max: 1.0,
                    title: {{ display: true, text: 'Failure Probability (0.0 - 1.0)' }}
                }},
                x: {{
                    title: {{ display: true, text: 'Bike Asset ID (Sorted by Priority)' }}
                }}
            }}
        }}
    }});
    // ----------------------------------------------------------------------------------


    // --- Populate Maintenance Table ---
    const tableBody = document.querySelector('#bikeTable tbody');
    bikes.forEach(bike => {{
        const row = document.createElement('tr');
        const riskClass = getRiskClass(bike.risk);

        row.innerHTML = `
            <td>${{bike.id}}</td>
            <td class="${{riskClass}}">${{formatScore(bike.risk)}}</td>
            <td class="${{getRiskClass(bike.brakes)}}">${{formatScore(bike.brakes)}}</td>
            <td class="${{getRiskClass(bike.chain)}}">${{formatScore(bike.chain)}}</td>
            <td class="${{getRiskClass(bike.tires)}}">${{formatScore(bike.tires)}}</td>
        `;
        tableBody.appendChild(row);
    }});

    // --- Populate Bike Selector & Initialize Detail Chart ---
    const select = document.getElementById('bikeSelect');
    const initialBikeId = bikes[0].id;

    bikes.forEach(bike => {{
        const option = document.createElement('option');
        option.value = bike.id;
        option.text = `Asset ID: ${{bike.id}} (Risk: ${{formatScore(bike.risk)}})`;
        if (bike.id === initialBikeId) {{
            option.selected = true;
        }}
        select.add(option);
    }});

    // Initialize Detail Chart
    const ctx = document.getElementById('bikeChart').getContext('2d');
    let bikeChart = new Chart(ctx, {{
        type: 'line',
        data: {{
            labels: ['Ride 1','Ride 2','Ride 3','Ride 4 (Latest)'],
            datasets: [{{
                label: `Asset ${{initialBikeId}} Vibration Score (Last 4 Rides)`,
                data: rideData[initialBikeId],
                borderColor: '#007bff',
                backgroundColor: 'rgba(0, 123, 255, 0.1)',
                fill: true,
                tension: 0.3
            }}]
        }},
        options: {{
            responsive: true,
            plugins: {{
                legend: {{ position: 'top' }},
                title: {{ display: true, text: 'Vibration Score Trend (Feature Pipeline Output)' }}
            }},
            scales: {{
                y: {{
                    min: 0,
                    max: 1.0,
                    title: {{ display: true, text: 'Vibration Score (0.0 - 1.0)' }}
                }}
            }}
        }}
    }});

    // Update Chart on Bike Change
    select.addEventListener('change', (e) => {{
        const bikeId = e.target.value;
        bikeChart.data.datasets[0].label = `Asset ${{bikeId}} Vibration Score (Last 4 Rides)`;
        bikeChart.data.datasets[0].data = rideData[bikeId];
        bikeChart.update();
    }});

    </script>
    </body>
    </html>
    """
    return HTML(html_template.format(
        bikes_js_json=bikes_js_json,
        ride_data_json=ride_data_json,
        route_coordinates_json=route_coordinates_json,
        fleet_risk_labels_json=fleet_risk_labels_json,
        fleet_risk_data_json=fleet_risk_data_json,
        fleet_risk_colors_json=fleet_risk_colors_json,
        avg_lon=avg_lon,
        avg_lat=avg_lat
    ))

# --- Execution ---
maintenance_priority_df, ride_data_for_chart = predict_component_failures(
    predictive_model,
    telemetry_simulator
)
# Note: The map will now display automatically without a token.
dashboard = generate_dashboard_html(maintenance_priority_df, ride_data_for_chart)
display(dashboard)