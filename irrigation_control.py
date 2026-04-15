import csv
import random
import time

def detect_water_stress(soil_moisture):
    """Detect water stress if soil moisture is below 40%."""
    return soil_moisture < 40.0

def detect_nutrient_stress(nutrient_level):
    """Detect nutrient stress if nutrient level is below 50%."""
    return nutrient_level < 50.0

def mamba_algorithm(soil_moisture, water_level, nutrient_level):
    """
    MAMBA Optimization Algorithm for Micro-Dose Irrigation System (MDIS):
    - Calculate stress: 100 - soil_moisture
    - Calculate optimal micro-dose water delivery based on soil moisture deficit and water level constraints
    - Micro-dose delivery: 0.1 to 2.0 liters per cycle
    - Irrigation status: ON if water delivery > 0, OFF otherwise
    - Detect specific stresses: water, nutrient
    """
    stress = 100 - soil_moisture

    # Detect specific stresses
    water_stress = detect_water_stress(soil_moisture)
    nutrient_stress = detect_nutrient_stress(nutrient_level)

    # Target soil moisture: 80%
    target_moisture = 80.0
    deficit = max(0, target_moisture - soil_moisture)

    # Base delivery calculation (micro-dose scale)
    base_delivery = deficit * 0.02  # Small multiplier for micro-dosing

    # Water level constraint: reduce delivery if water level is low
    water_constraint = water_level / 100.0
    optimal_water_delivery = min(base_delivery, base_delivery * water_constraint)

    # Cap at micro-dose range: 0.1 to 2.0 liters
    optimal_water_delivery = max(0.1, min(2.0, optimal_water_delivery)) if optimal_water_delivery > 0 else 0.0

    # Irrigation status based on water stress
    irrigation_status = "ON" if water_stress else "OFF"

    return stress, irrigation_status, optimal_water_delivery, water_stress, nutrient_stress

def main():
    print("Automated Micro Irrigation System using Mamba Algorithm")
    print("Monitoring stress and water levels...\n")

    # Read CSV data
    data = []
    with open('TARP.csv', mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            data.append(row)

    cumulative_irrigation_time = 0.0  # Track total time irrigation is ON
    total_rows = 0
    matches = 0

    for row in data:
        # Extract sensor readings from CSV
        soil_moisture = float(row['soil moisture'])
        water_level = 100.0  # Assume full water level
        nutrient_level = (float(row['N']) + float(row['P']) + float(row['K'])) / 3.0

        # Calculate stress, irrigation status, optimal water delivery, and specific stresses
        stress, irrigation_status, water_delivery, water_stress, nutrient_stress = mamba_algorithm(soil_moisture, water_level, nutrient_level)

        # Track accuracy
        total_rows += 1
        if irrigation_status == row['status']:
            matches += 1

        # Update cumulative irrigation time if ON
        if irrigation_status == "ON":
            cumulative_irrigation_time += 5.0

        # Display status
        print(f"Soil Moisture: {soil_moisture:.2f}%")
        print(f"Water Level: {water_level:.2f}%")
        print(f"Nutrient Level: {nutrient_level:.2f}%")
        print(f"Stress Level: {stress:.2f}")
        print(f"Water Stress: {'Yes' if water_stress else 'No'}")
        print(f"Nutrient Stress: {'Yes' if nutrient_stress else 'No'}")
        print(f"Irrigation Status: {irrigation_status}")
        print(f"CSV Status: {row['status']}")
        print(f"Optimal Water Delivery: {water_delivery:.2f} liters")
        print(f"Cumulative Irrigation Time: {cumulative_irrigation_time:.1f} seconds")
        print("-" * 50)

    accuracy = (matches / total_rows) * 100 if total_rows > 0 else 0
    print(f"Final Cumulative Irrigation Time: {cumulative_irrigation_time:.1f} seconds")
    print(f"Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()
