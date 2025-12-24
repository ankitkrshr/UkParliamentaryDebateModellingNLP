import pandas as pd

df = pd.read_csv("../dataset/ukparl_dataset_cleaned.csv")

MACRO_MAP = {
    "Economy_Finance": [
        "The_Economy", "Budget_Resolutions_and_Economic_Situation",
        "Basic_Payment_Scheme", "Corporate_Economic_Crime",
        "Local_Government_Funding", "Low_Pay", "SMEs",
        "Small_Businesses_Late_Payments", "Small_Businesses_West_Yorkshire",
        "Regional_Growth_Midlands_Engine",
        "Short_Money_and_Policy_Development_Grant",
        "Spending_Review_and_Autumn_Statement_Wales",
        "Tobacco_Levy"
    ],

    "Health_Social_Care": [
        "NHS_Financial_Performance", "Mental_Health_(Higher_Education_Institutions)",
        "Cardiac_Screening_Young_People", "Diagnostic_Testing_(Primary_Care)",
        "Mesothelioma_Research", "Non-hospital_Care",
        "Nurse_Training_Places", "Student_Nursing_(Finance)",
        "Swine_Flu_Vaccination_Compensation",
        "Katie_Road_NHS_Walk-in_Centre",
        "Translarna_(Duchenne_Muscular_Dystrophy)"
    ],

    "Energy_Environment": [
        "Energy_Bill_[Lords]", "UK_Energy_Market",
        "Biomass_Energy", "Oil_and_Gas",
        "Hinkley_Point_C_Reactor",
        "Flood_Defence_Schemes", "Flood_Defences",
        "Flood_Plans_(Gloucestershire)", "Floods_Effect_on_Businesses",
        "Coastal_Flood_Risk", "Storm_Eva_Local_Authority_Support"
    ],

    "Defence_Foreign_Affairs": [
        "Military_Assistance_(Ukraine)", "Reserve_Forces",
        "F-35_Programme", "Type_26_Frigates",
        "Libyan_Personnel_Bassingbourn_Barracks",
        "Prevention_and_Suppression_of_Terrorism",
        "Syria_Russian_Redeployment_and_the_Peace_Process",
        "Britain_in_the_World",
        "Commonwealth_Trade_and_Diplomatic_Connections",
        "Tunisia", "Raif_Badawi"
    ],

    "Governance_Law": [
        "Criminal_Sentencing_Leniency", "Lambeth_County_Court",
        "Torquay_MagistratesΓÇÖ_Court",
        "Coroners_Out-of-Hours_Service",
        "House_Business_Committee_Proposal",
        "English_Votes_on_English_Laws",
        "European_Union_(Approvals)_Bill_[Lords]",
        "Voting_Rights_(MPs)",
        "Palace_of_Westminster_(Restoration_and_Renewal)",
        "Whitehall_Estate",
        "Franchise_for_London_Elections"
    ],

    "Education_Youth": [
        "Failing_Schools", "Ofsted_Inspections_(SchoolsΓÇÖ_Rights_of_Challenge)",
        "School_Places_Chelmsford",
        "Secondary_School_Pupils_(Kettering)",
        "Disadvantaged_Children"
    ],

    "Employment_Welfare": [
        "Access_to_Jobs_(Disabled_People)",
        "Disabilities_Employment_Gap",
        "Employment_Status_(Review)",
        "Benefit_Overpayments",
        "Welfare_Reform_Gender_Equality",
        "Staff_Working_Conditions"
    ],

    "Transport_Infrastructure": [
        "Southeastern_Train_Services",
        "Stockton_to_Darlington_Railway",
        "Tyne_and_Wear_Metro",
        "Emergency_Towing_Vessels_Northern_Isles",
        "Universal_Service_Obligation_(Broadband)",
        "Speed_Limits_on_Roads_(Devolved_Powers)"
    ],

    "Society_Communities": [
        "Homelessness",
        "Rogue_Landlords",
        "Anti-social_Behaviour_in_Rushey_Fields_Park_(Leicester)",
        "Grassroots_Sport_Deprived_Areas",
        "Women_and_Girls_in_Sport",
        "Rugby_World_Cup_2015",
        "Champions_League_(Cardiff)",
        "Poppi_Worthington"
    ],

    "International_Humanitarian": [
        "Refugee_Crisis",
        "Refugees_UK_Government_Policy",
        "Syrian_Refugees_Resettlement",
        "Humanitarian_Crisis_in_the_Mediterranean_and_Europe",
        "Immigration_of_Children",
        "Female_Economic_Empowerment_Poorest_Countries"
    ]
}

def map_macro(label):
    for macro, labels in MACRO_MAP.items():
        if label in labels:
            return macro
    return "Other"

df["macro_label"] = df["label"].apply(map_macro)

df.to_csv("../dataset/ukparl_dataset_macro.csv", index=False)

print(df["macro_label"].value_counts())
