/**
 * ML Lab - Regression Page JavaScript
 */

document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const tickerInput = document.getElementById('tickerInput');
    const tickerSuggestions = document.getElementById('tickerSuggestions');
    const daysSlider = document.getElementById('daysSlider');
    const daysValue = document.getElementById('daysValue');
    const modelBtns = document.querySelectorAll('.model-btn');
    const predictBtn = document.getElementById('predictBtn');
    const stockInfoCard = document.getElementById('stockInfoCard');
    const currentPrice = document.getElementById('currentPrice');
    const stockTicker = document.getElementById('stockTicker');
    const predictionsCard = document.getElementById('predictionsCard');
    const predictionsList = document.getElementById('predictionsList');
    const chartPlaceholder = document.getElementById('chartPlaceholder');
    const comparisonCard = document.getElementById('comparisonCard');
    const comparisonGrid = document.getElementById('comparisonGrid');
    const chartLegend = document.getElementById('chartLegend');

    let selectedModel = 'linear';
    let stockChart = null;

    // Ticker Input
    tickerInput.addEventListener('focus', () => {
        tickerSuggestions.classList.add('show');
    });

    tickerInput.addEventListener('blur', () => {
        setTimeout(() => tickerSuggestions.classList.remove('show'), 200);
    });

    tickerInput.addEventListener('input', () => {
        tickerInput.value = tickerInput.value.toUpperCase();
    });

    // Ticker Suggestions
    document.querySelectorAll('.suggestion').forEach(suggestion => {
        suggestion.addEventListener('click', () => {
            tickerInput.value = suggestion.dataset.ticker;
            tickerSuggestions.classList.remove('show');
        });
    });

    // Days Slider
    daysSlider.addEventListener('input', () => {
        daysValue.textContent = `${daysSlider.value} days`;
    });

    // Model Selection
    modelBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            modelBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            selectedModel = btn.dataset.model;
        });
    });

    // Predict Button
    predictBtn.addEventListener('click', async () => {
        const ticker = tickerInput.value.trim().toUpperCase();
        if (!ticker) {
            alert('Please enter a stock ticker');
            return;
        }

        // Show loading
        const btnText = predictBtn.querySelector('.btn-text');
        const btnLoader = predictBtn.querySelector('.btn-loader');
        btnText.textContent = 'Predicting...';
        btnLoader.style.display = 'block';
        predictBtn.disabled = true;

        try {
            const response = await fetch('/api/regression/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    ticker: ticker,
                    model: selectedModel,
                    days: parseInt(daysSlider.value)
                })
            });

            const data = await response.json();

            if (data.error) {
                alert('Error: ' + data.error);
                return;
            }

            if (selectedModel === 'all') {
                showComparisonResults(data.results);
            } else {
                showPredictionResults(data.result);
            }

        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while predicting stock prices.');
        } finally {
            btnText.textContent = 'Predict Prices';
            btnLoader.style.display = 'none';
            predictBtn.disabled = false;
        }
    });

    // Show Prediction Results
    function showPredictionResults(result) {
        // Show stock info
        stockInfoCard.style.display = 'block';
        currentPrice.textContent = `$${result.current_price.toFixed(2)}`;
        stockTicker.textContent = result.ticker;

        // Show predictions
        predictionsCard.style.display = 'block';
        predictionsList.innerHTML = '';

        result.predictions.forEach((price, index) => {
            const change = ((price - result.current_price) / result.current_price * 100).toFixed(2);
            const isUp = change >= 0;

            const item = document.createElement('div');
            item.className = 'prediction-item fade-in';
            item.style.animationDelay = `${index * 0.05}s`;
            item.innerHTML = `
                <span class="prediction-date">${result.future_dates[index]}</span>
                <span class="prediction-price">$${price.toFixed(2)}</span>
                <span class="prediction-change ${isUp ? 'up' : 'down'}">
                    ${isUp ? '+' : ''}${change}%
                </span>
            `;
            predictionsList.appendChild(item);
        });

        // Hide comparison
        comparisonCard.style.display = 'none';

        // Update chart
        updateChart(result);
    }

    // Show Comparison Results
    function showComparisonResults(results) {
        // Show stock info from first result
        const firstResult = Object.values(results).find(r => !r.error);
        if (firstResult) {
            stockInfoCard.style.display = 'block';
            currentPrice.textContent = `$${firstResult.current_price.toFixed(2)}`;
            stockTicker.textContent = firstResult.ticker;
        }

        // Hide single predictions
        predictionsCard.style.display = 'none';

        // Show comparison
        comparisonCard.style.display = 'block';
        comparisonGrid.innerHTML = '';

        for (const [modelName, result] of Object.entries(results)) {
            if (result.error) continue;

            const lastPrediction = result.predictions[result.predictions.length - 1];
            const change = ((lastPrediction - result.current_price) / result.current_price * 100).toFixed(2);

            const item = document.createElement('div');
            item.className = 'comparison-item fade-in';
            item.innerHTML = `
                <div class="comparison-model">${formatModelName(modelName)}</div>
                <div class="comparison-prediction ${modelName}">
                    $${lastPrediction.toFixed(2)}
                </div>
                <div class="prediction-change ${change >= 0 ? 'up' : 'down'}">
                    ${change >= 0 ? '+' : ''}${change}% (${daysSlider.value} days)
                </div>
            `;
            comparisonGrid.appendChild(item);
        }

        // Update chart with both models
        updateComparisonChart(results);
    }

    // Update Chart
    function updateChart(result) {
        chartPlaceholder.style.display = 'none';

        const ctx = document.getElementById('stockChart').getContext('2d');

        // Destroy existing chart
        if (stockChart) {
            stockChart.destroy();
        }

        // Prepare data
        const historicalDates = result.historical.dates;
        const historicalPrices = result.historical.prices;
        const futureDates = result.future_dates;
        const predictions = result.predictions;

        // Combine dates
        const allDates = [...historicalDates, ...futureDates];

        // Historical data with nulls for future
        const historicalData = [...historicalPrices, ...Array(futureDates.length).fill(null)];

        // Prediction data with nulls for historical (connect from last historical point)
        const predictionData = [
            ...Array(historicalDates.length - 1).fill(null),
            historicalPrices[historicalPrices.length - 1],
            ...predictions
        ];

        // Update legend
        chartLegend.innerHTML = `
            <div class="legend-item">
                <span class="legend-color" style="background: #4361ee;"></span>
                Historical
            </div>
            <div class="legend-item">
                <span class="legend-color" style="background: #00f5d4;"></span>
                ${formatModelName(result.model)} Prediction
            </div>
        `;

        stockChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: allDates,
                datasets: [
                    {
                        label: 'Historical',
                        data: historicalData,
                        borderColor: '#4361ee',
                        backgroundColor: 'rgba(67, 97, 238, 0.1)',
                        fill: true,
                        tension: 0.1,
                        pointRadius: 0,
                        pointHoverRadius: 5
                    },
                    {
                        label: formatModelName(result.model),
                        data: predictionData,
                        borderColor: '#00f5d4',
                        backgroundColor: 'rgba(0, 245, 212, 0.1)',
                        fill: true,
                        tension: 0.1,
                        borderDash: [5, 5],
                        pointRadius: 3,
                        pointHoverRadius: 6
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: {
                    intersect: false,
                    mode: 'index'
                },
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        backgroundColor: '#1a1a25',
                        titleColor: '#fff',
                        bodyColor: '#a0a0b0',
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1,
                        padding: 12,
                        callbacks: {
                            label: function(context) {
                                if (context.raw === null) return null;
                                return `${context.dataset.label}: $${context.raw.toFixed(2)}`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)'
                        },
                        ticks: {
                            color: '#606070',
                            maxTicksLimit: 10
                        }
                    },
                    y: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)'
                        },
                        ticks: {
                            color: '#606070',
                            callback: function(value) {
                                return '$' + value.toFixed(0);
                            }
                        }
                    }
                }
            }
        });
    }

    // Update Comparison Chart
    function updateComparisonChart(results) {
        chartPlaceholder.style.display = 'none';

        const ctx = document.getElementById('stockChart').getContext('2d');

        if (stockChart) {
            stockChart.destroy();
        }

        const datasets = [];
        let allDates = [];

        // Get historical data from first result
        const firstResult = Object.values(results).find(r => !r.error);
        if (!firstResult) return;

        const historicalDates = firstResult.historical.dates;
        const historicalPrices = firstResult.historical.prices;
        const futureDates = firstResult.future_dates;

        allDates = [...historicalDates, ...futureDates];

        // Historical dataset
        const historicalData = [...historicalPrices, ...Array(futureDates.length).fill(null)];
        datasets.push({
            label: 'Historical',
            data: historicalData,
            borderColor: '#4361ee',
            backgroundColor: 'rgba(67, 97, 238, 0.1)',
            fill: true,
            tension: 0.1,
            pointRadius: 0
        });

        // Prediction datasets
        const colors = {
            linear: '#00f5d4',
            lstm: '#f72585'
        };

        for (const [modelName, result] of Object.entries(results)) {
            if (result.error) continue;

            const predictionData = [
                ...Array(historicalDates.length - 1).fill(null),
                historicalPrices[historicalPrices.length - 1],
                ...result.predictions
            ];

            datasets.push({
                label: formatModelName(modelName),
                data: predictionData,
                borderColor: colors[modelName] || '#fff',
                backgroundColor: `${colors[modelName]}20` || 'rgba(255,255,255,0.1)',
                fill: false,
                tension: 0.1,
                borderDash: [5, 5],
                pointRadius: 3
            });
        }

        // Update legend
        chartLegend.innerHTML = `
            <div class="legend-item">
                <span class="legend-color" style="background: #4361ee;"></span>
                Historical
            </div>
            <div class="legend-item">
                <span class="legend-color" style="background: #00f5d4;"></span>
                Linear Regression
            </div>
            <div class="legend-item">
                <span class="legend-color" style="background: #f72585;"></span>
                LSTM
            </div>
        `;

        stockChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: allDates,
                datasets: datasets
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: {
                    intersect: false,
                    mode: 'index'
                },
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        backgroundColor: '#1a1a25',
                        titleColor: '#fff',
                        bodyColor: '#a0a0b0',
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1,
                        padding: 12,
                        callbacks: {
                            label: function(context) {
                                if (context.raw === null) return null;
                                return `${context.dataset.label}: $${context.raw.toFixed(2)}`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)'
                        },
                        ticks: {
                            color: '#606070',
                            maxTicksLimit: 10
                        }
                    },
                    y: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)'
                        },
                        ticks: {
                            color: '#606070',
                            callback: function(value) {
                                return '$' + value.toFixed(0);
                            }
                        }
                    }
                }
            }
        });
    }

    // Format Model Name
    function formatModelName(name) {
        const names = {
            'linear': 'Linear Regression',
            'lstm': 'LSTM'
        };
        return names[name] || name;
    }
});

