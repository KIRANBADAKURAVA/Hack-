document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const btn = document.getElementById('predict-btn');
    const resultContainer = document.getElementById('result-container');
    const predictionAmount = document.getElementById('prediction-amount');

    // Get values
    const data = {
        recency: document.getElementById('recency').value,
        tenure: document.getElementById('tenure').value,
        frequency: document.getElementById('frequency').value,
        unique_items: document.getElementById('unique_items').value,
        total_quantity: document.getElementById('total_quantity').value,
        monetary: document.getElementById('monetary').value,
        max_order_spend: document.getElementById('max_order_spend').value,
        avg_order_value: document.getElementById('avg_order_value').value,
        inter_purchase_time: document.getElementById('inter_purchase_time').value,
        purchase_volatility: document.getElementById('purchase_volatility').value,
        is_uk: document.getElementById('is_uk').checked ? 1 : 0
    };



    // Show loading state
    btn.classList.add('loading');
    btn.disabled = true;
    resultContainer.classList.add('hidden');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (result.success) {
            // Success! Update UI
            predictionAmount.innerText = result.prediction.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
            resultContainer.classList.remove('hidden');
            resultContainer.scrollIntoView({ behavior: 'smooth' });
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        console.error('Fetch error:', error);
        alert('An error occurred while fetching the prediction.');
    } finally {
        // Reset button
        btn.classList.remove('loading');
        btn.disabled = false;
    }
});
