// Variables globales pour les graphiques
let gaugeChart = null;
let probabilityChart = null;
let comparisonChart = null;
let radarChart = null;
let riskIndicatorsChart = null;

// Gestion du formulaire
document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = {
        nom: document.getElementById('nom').value,
        prenom: document.getElementById('prenom').value,
        pregnancies: parseFloat(document.getElementById('pregnancies').value),
        glucose: parseFloat(document.getElementById('glucose').value),
        bloodPressure: parseFloat(document.getElementById('bloodPressure').value),
        skinThickness: parseFloat(document.getElementById('skinThickness').value),
        insulin: parseFloat(document.getElementById('insulin').value),
        bmi: parseFloat(document.getElementById('bmi').value),
        diabetesPedigreeFunction: parseFloat(document.getElementById('diabetesPedigreeFunction').value),
        age: parseFloat(document.getElementById('age').value)
    };
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data, formData.nom, formData.prenom);
        } else {
            alert('Erreur: ' + data.error);
        }
    } catch (error) {
        alert('Erreur lors de la prédiction: ' + error.message);
    }
});

function displayResults(data, nom, prenom) {
    // Afficher la section résultats
    document.getElementById('results').style.display = 'block';
    document.getElementById('patientName').textContent = `🔮 RÉSULTAT POUR ${nom.toUpperCase()} ${prenom.toUpperCase()}`;
    
    // Diagnostic
    const diagnosisText = document.getElementById('diagnosisText');
    const probabilityText = document.getElementById('probabilityText');
    
    if (data.prediction === 1) {
        diagnosisText.textContent = '⚠️ DIAGNOSTIC: DIABÉTIQUE';
        diagnosisText.className = 'diagnosis-diabetic';
    } else {
        diagnosisText.textContent = '✅ DIAGNOSTIC: NON-DIABÉTIQUE';
        diagnosisText.className = 'diagnosis-healthy';
    }
    
    probabilityText.textContent = `Probabilité: ${(data.probability_diabetic * 100).toFixed(2)}%`;
    
    // Créer les graphiques
    createGaugeChart(data.probability_diabetic);
    createProbabilityChart(data.probability_healthy, data.probability_diabetic);
    createComparisonChart(data.charts.comparison);
    createRadarChart(data.charts.radar);
    createRiskIndicatorsChart(data.charts.risk_indicators);
    displayRiskScore(data.charts.risk_score);
    
    // Facteurs de risque
    const riskFactorsList = document.getElementById('riskFactorsList');
    riskFactorsList.innerHTML = '';
    if (data.risk_factors.length === 0) {
        riskFactorsList.innerHTML = '<li>Aucun facteur de risque majeur détecté</li>';
    } else {
        data.risk_factors.forEach(factor => {
            const li = document.createElement('li');
            li.textContent = `• ${factor}`;
            riskFactorsList.appendChild(li);
        });
    }
    
    // Recommandations
    const recommendationsList = document.getElementById('recommendationsList');
    recommendationsList.innerHTML = '';
    data.recommendations.forEach(rec => {
        const li = document.createElement('li');
        li.textContent = rec;
        recommendationsList.appendChild(li);
    });
    
    // Scroll vers les résultats
    document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
}

function createGaugeChart(probability) {
    const ctx = document.getElementById('gaugeChart').getContext('2d');
    
    if (gaugeChart) {
        gaugeChart.destroy();
    }
    
    // Déterminer la couleur basée sur la probabilité - BLEU au lieu de violet
    let color = '#10B981'; // vert émeraude
    if (probability > 0.6) {
        color = '#EF4444'; // rouge
    } else if (probability > 0.4) {
        color = '#F59E0B'; // orange
    } else {
        color = '#0EA5E9'; // BLEU CIEL
    }
    
    gaugeChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            datasets: [{
                data: [probability, 1 - probability],
                backgroundColor: [color, '#E5E7EB'],
                borderWidth: 0
            }]
        },
        options: {
            rotation: -90,
            circumference: 180,
            cutout: '70%',
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    enabled: false
                }
            },
            maintainAspectRatio: true
        },
        plugins: [{
            id: 'gaugeText',
            beforeDraw: (chart) => {
                const ctx = chart.ctx;
                const centerX = chart.chartArea.left + (chart.chartArea.right - chart.chartArea.left) / 2;
                const centerY = chart.chartArea.top + (chart.chartArea.bottom - chart.chartArea.top) / 2 + 20;
                
                ctx.save();
                ctx.font = 'bold 36px Arial';
                ctx.fillStyle = '#1F2937';
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText(`${(probability * 100).toFixed(1)}%`, centerX, centerY);
                
                ctx.font = '14px Arial';
                ctx.fillStyle = '#6B7280';
                ctx.fillText('Risque de diabète', centerX, centerY + 30);
                ctx.restore();
            }
        }]
    });
}

function createProbabilityChart(probHealthy, probDiabetic) {
    const ctx = document.getElementById('probabilityChart').getContext('2d');
    
    if (probabilityChart) {
        probabilityChart.destroy();
    }
    
    probabilityChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Non-Diabétique', 'Diabétique'],
            datasets: [{
                label: 'Probabilité',
                data: [probHealthy, probDiabetic],
                backgroundColor: [
                    probHealthy > probDiabetic ? '#10B981' : '#E5E7EB',
                    probDiabetic > probHealthy ? '#EF4444' : '#E5E7EB'
                ],
                borderColor: '#333',
                borderWidth: 2
            }]
        },
        options: {
            indexAxis: 'y',
            scales: {
                x: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        callback: function(value) {
                            return (value * 100).toFixed(0) + '%';
                        },
                        font: { size: 12 }
                    }
                },
                y: {
                    ticks: {
                        font: { size: 12 }
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return (context.parsed.x * 100).toFixed(2) + '%';
                        }
                    }
                }
            }
        }
    });
}

function createComparisonChart(comparisonData) {
    const ctx = document.getElementById('comparisonChart').getContext('2d');
    
    if (comparisonChart) {
        comparisonChart.destroy();
    }
    
    comparisonChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: comparisonData.params,
            datasets: [
                {
                    label: 'Patient',
                    data: comparisonData.patient_values,
                    backgroundColor: 'rgba(14, 165, 233, 0.8)',
                    borderColor: '#0EA5E9',
                    borderWidth: 2
                },
                {
                    label: 'Valeurs normales',
                    data: comparisonData.normal_values,
                    backgroundColor: 'rgba(16, 185, 129, 0.8)',
                    borderColor: '#10B981',
                    borderWidth: 2
                }
            ]
        },
        options: {
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        font: { size: 13 }
                    }
                },
                x: {
                    ticks: {
                        font: { size: 13 }
                    }
                }
            },
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                    labels: {
                        font: { size: 13 }
                    }
                }
            }
        }
    });
}

function createRadarChart(radarData) {
    const ctx = document.getElementById('radarChart').getContext('2d');
    
    if (radarChart) {
        radarChart.destroy();
    }
    
    radarChart = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: radarData.categories,
            datasets: [{
                label: 'Profil de risque',
                data: radarData.values,
                backgroundColor: 'rgba(239, 68, 68, 0.2)',
                borderColor: '#EF4444',
                borderWidth: 2,
                pointBackgroundColor: '#EF4444',
                pointBorderColor: '#fff',
                pointHoverBackgroundColor: '#fff',
                pointHoverBorderColor: '#EF4444'
            }]
        },
        options: {
            scales: {
                r: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        stepSize: 0.2,
                        font: { size: 11 }
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}

function createRiskIndicatorsChart(riskIndicators) {
    const ctx = document.getElementById('riskIndicatorsChart').getContext('2d');
    
    if (riskIndicatorsChart) {
        riskIndicatorsChart.destroy();
    }
    
    riskIndicatorsChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['BMI Élevé', 'Pression Élevée', 'Glucose Élevé'],
            datasets: [{
                label: 'Statut',
                data: [
                    riskIndicators.bmi,
                    riskIndicators.bp,
                    riskIndicators.glucose
                ],
                backgroundColor: [
                    riskIndicators.bmi === 1 ? '#EF4444' : '#10B981',
                    riskIndicators.bp === 1 ? '#EF4444' : '#10B981',
                    riskIndicators.glucose === 1 ? '#EF4444' : '#10B981'
                ],
                borderColor: '#333',
                borderWidth: 2
            }]
        },
        options: {
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        stepSize: 1,
                        callback: function(value) {
                            return value === 1 ? 'Élevé' : 'Normal';
                        },
                        font: { size: 12 }
                    }
                },
                x: {
                    ticks: {
                        font: { size: 12 }
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}

function displayRiskScore(riskScore) {
    const container = document.getElementById('riskScoreDisplay');
    container.innerHTML = '';
    
    const levels = [
        { name: 'Faible (0-1)', class: 'risk-low', range: [0, 1] },
        { name: 'Moyen (2)', class: 'risk-medium', range: [2, 2] },
        { name: 'Élevé (3)', class: 'risk-high', range: [3, 3] }
    ];
    
    levels.forEach(level => {
        const span = document.createElement('span');
        span.className = `risk-level ${level.class}`;
        span.textContent = level.name;
        
        if (riskScore >= level.range[0] && riskScore <= level.range[1]) {
            span.style.transform = 'scale(1.1)';
            span.style.boxShadow = '0 5px 15px rgba(0, 0, 0, 0.3)';
        }
        
        container.appendChild(span);
    });
    
    const scoreText = document.createElement('p');
    scoreText.style.marginTop = '20px';
    scoreText.style.fontSize = '1.2em';
    scoreText.style.fontWeight = '600';
    scoreText.textContent = `Score actuel: ${riskScore}/3`;
    container.appendChild(scoreText);
}
