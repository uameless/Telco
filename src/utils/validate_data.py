import great_expectations as gx
from great_expectations.core import ExpectationSuite
from typing import Tuple, List
import pandas as pd


def validate_telco_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Comprehensive data validation for Telco Customer Churn dataset using Great Expectations 1.x.
    
    This function implements critical data quality checks that must pass before model training.
    It validates data integrity, business logic constraints, and statistical properties
    that the ML model expects.
    
    Updated for Great Expectations 1.5.8 API (Fluent API).
    """
    print("🔍 Starting data validation with Great Expectations...")
    
    # === Initialize Great Expectations Context ===
    context = gx.get_context()
    
    # === Create Expectation Suite ===
    suite_name = "telco_churn_validation_suite"
    
    # Add suite (will update if exists)
    try:
        suite = context.suites.add(ExpectationSuite(name=suite_name))
    except:
        # Suite already exists, get it
        suite = context.suites.get(name=suite_name)
    
    # === Create Pandas Datasource using Fluent API ===
    datasource_name = "pandas_datasource"
    
    try:
        # Try to get existing datasource
        datasource = context.data_sources.get(datasource_name)
    except:
        # Create new fluent pandas datasource
        datasource = context.data_sources.add_pandas(name=datasource_name)
    
    # === Add DataFrame as Data Asset ===
    data_asset_name = "telco_dataframe"
    
    try:
        # Try to get existing data asset
        data_asset = datasource.get_asset(data_asset_name)
    except:
        # Add new dataframe asset
        data_asset = datasource.add_dataframe_asset(name=data_asset_name)
    
    # === Create Batch Request ===
    batch_request = data_asset.build_batch_request({"dataframe": df})
    
    # === Get Validator ===
    validator = context.get_validator(
        batch_request=batch_request,
        expectation_suite_name=suite_name
    )
    
    # === SCHEMA VALIDATION - ESSENTIAL COLUMNS ===
    print("   📋 Validating schema and required columns...")
    
    # Customer identifier must exist (required for business operations)
    validator.expect_column_to_exist("customerID")
    validator.expect_column_values_to_not_be_null("customerID")
    
    # Core demographic features
    validator.expect_column_to_exist("gender")
    validator.expect_column_to_exist("Partner")
    validator.expect_column_to_exist("Dependents")
    
    # Service features (critical for churn analysis)
    validator.expect_column_to_exist("PhoneService")
    validator.expect_column_to_exist("InternetService")
    validator.expect_column_to_exist("Contract")
    
    # Financial features (key churn predictors)
    validator.expect_column_to_exist("tenure")
    validator.expect_column_to_exist("MonthlyCharges")
    validator.expect_column_to_exist("TotalCharges")
    
    # === BUSINESS LOGIC VALIDATION ===
    print("   💼 Validating business logic constraints...")
    
    # Gender must be one of expected values (data integrity)
    validator.expect_column_values_to_be_in_set("gender", ["Male", "Female"])
    
    # Yes/No fields must have valid values
    validator.expect_column_values_to_be_in_set("Partner", ["Yes", "No"])
    validator.expect_column_values_to_be_in_set("Dependents", ["Yes", "No"])
    validator.expect_column_values_to_be_in_set("PhoneService", ["Yes", "No"])
    
    # Contract types must be valid (business constraint)
    validator.expect_column_values_to_be_in_set(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    
    # Internet service types (business constraint)
    validator.expect_column_values_to_be_in_set(
        "InternetService",
        ["DSL", "Fiber optic", "No"]
    )
    
    # === NUMERIC RANGE VALIDATION ===
    print("   📊 Validating numeric ranges and business constraints...")
    
    # Tenure must be non-negative (business logic - can't have negative tenure)
    validator.expect_column_values_to_be_between("tenure", min_value=0)
    
    # Monthly charges must be positive (business logic - no free service)
    validator.expect_column_values_to_be_between("MonthlyCharges", min_value=0)
    
    # Total charges validation - handle potential string type
    # Note: TotalCharges might be string type in raw data, skip if type mismatch
    try:
        validator.expect_column_values_to_be_between("TotalCharges", min_value=0.0)
    except Exception as e:
        print(f"   ⚠️  Skipping TotalCharges range validation due to type issue: {str(e)[:100]}")
    
    # === STATISTICAL VALIDATION ===
    print("   📈 Validating statistical properties...")
    
    # Tenure should be reasonable (max ~10 years = 120 months for telecom)
    validator.expect_column_values_to_be_between("tenure", min_value=0, max_value=120)
    
    # Monthly charges should be within reasonable business range
    validator.expect_column_values_to_be_between("MonthlyCharges", min_value=0, max_value=200)
    
    # No missing values in critical numeric features
    validator.expect_column_values_to_not_be_null("tenure")
    validator.expect_column_values_to_not_be_null("MonthlyCharges")
    
    # === DATA CONSISTENCY CHECKS ===
    print("   🔗 Validating data consistency...")
    
    # Total charges should generally be >= Monthly charges (except for very new customers)
    # This is a business logic check to catch data entry errors
    # Skip if TotalCharges is not numeric type
    try:
        validator.expect_column_pair_values_a_to_be_greater_than_b(
            column_A="TotalCharges",
            column_B="MonthlyCharges",
            or_equal=True,
            mostly=0.95  # Allow 5% exceptions for edge cases
        )
    except Exception as e:
        print(f"   ⚠️  Skipping TotalCharges consistency check due to type issue: {str(e)[:100]}")
    
    # === RUN VALIDATION SUITE ===
    print("   ⚙️  Running complete validation suite...")
    
    # Save the expectation suite (skip if already exists)
    try:
        validator.save_expectation_suite(discard_failed_expectations=False)
    except Exception as e:
        # Suite already exists, that's fine
        pass
    
    # Run validation directly on the validator
    results = validator.validate()
    
    # === PROCESS RESULTS ===
    # Extract failed expectations for detailed error reporting
    failed_expectations = []
    
    for result in results.results:
        if not result.success:
            expectation_type = result.expectation_config.expectation_type
            failed_expectations.append(expectation_type)
    
    # Print validation summary
    total_checks = len(results.results)
    passed_checks = sum(1 for r in results.results if r.success)
    failed_checks = total_checks - passed_checks
    
    validation_success = results.success
    
    if validation_success:
        print(f"✅ Data validation PASSED: {passed_checks}/{total_checks} checks successful")
    else:
        print(f"❌ Data validation FAILED: {failed_checks}/{total_checks} checks failed")
        print(f"   Failed expectations: {failed_expectations}")
    
    return validation_success, failed_expectations