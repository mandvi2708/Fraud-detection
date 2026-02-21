import fraud_detection as fd

def main():
    print("Starting Fraud Detection System...")
    
    # Generate data
    generator = fd.SyntheticTransactionGenerator()
    df = generator.generate_transactions(15000)
    
    # Feature engineering
    engineer = fd.FeatureEngineer(df)
    df, features = engineer.engineer_all_features()
    
    # Train model
    model = fd.FraudDetectionModel()
    X_train, X_test, y_train, y_test, _, X_test_df = model.prepare_data(df, features)
    model.train_xgboost(X_train, y_train)
    
    # Evaluate
    y_pred, y_proba = model.predict(X_test)
    evaluator = fd.ModelEvaluator()
    metrics = evaluator.evaluate(y_test, y_pred, y_proba)
    
    print("\nFinal Results:")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1-Score: {metrics['f1_score']:.3f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")

if __name__ == "__main__":
    main()
