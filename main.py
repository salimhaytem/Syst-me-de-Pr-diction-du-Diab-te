print("1 - Télécharger dataset")
print("2 - Entraîner modèle")
print("3 - Tester patient")

choice = input("Choix : ")

if choice == "1":
    import scripts.download_dataset
elif choice == "2":
    import scripts.train_model_improved
elif choice == "3":
    import scripts.predict_patient
else:
    print("Choix invalide")
