"""Web dashboard for real-time metrics visualization."""

import json
import threading
from typing import Dict, Optional
import logging
from pathlib import Path

try:
    from flask import Flask, jsonify, render_template_string
    from flask_cors import CORS
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    Flask = jsonify = render_template_string = None
    CORS = None

logger = logging.getLogger(__name__)


# HTML template for dashboard
DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>DDLF Training Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .metric-card { border: 1px solid #ddd; padding: 15px; margin: 10px; display: inline-block; width: 200px; }
        .metric-value { font-size: 24px; font-weight: bold; }
        .metric-label { color: #666; }
        canvas { max-width: 800px; }
    </style>
</head>
<body>
    <h1>DDLF Training Dashboard</h1>
    <div id="metrics"></div>
    <canvas id="lossChart"></canvas>
    <canvas id="throughputChart"></canvas>
    
    <script>
        const lossCtx = document.getElementById('lossChart').getContext('2d');
        const throughputCtx = document.getElementById('throughputChart').getContext('2d');
        
        const lossChart = new Chart(lossCtx, {
            type: 'line',
            data: { labels: [], datasets: [{ label: 'Loss', data: [] }] },
            options: { responsive: true }
        });
        
        const throughputChart = new Chart(throughputCtx, {
            type: 'line',
            data: { labels: [], datasets: [{ label: 'Throughput (samples/s)', data: [] }] },
            options: { responsive: true }
        });
        
        function updateMetrics(data) {
            const metricsDiv = document.getElementById('metrics');
            metricsDiv.innerHTML = '';
            
            for (const [key, value] of Object.entries(data)) {
                const card = document.createElement('div');
                card.className = 'metric-card';
                card.innerHTML = `
                    <div class="metric-label">${key}</div>
                    <div class="metric-value">${value.toFixed(4)}</div>
                `;
                metricsDiv.appendChild(card);
            }
        }
        
        function updateCharts(data) {
            if (data.loss !== undefined) {
                lossChart.data.labels.push(lossChart.data.labels.length);
                lossChart.data.datasets[0].data.push(data.loss);
                if (lossChart.data.labels.length > 100) {
                    lossChart.data.labels.shift();
                    lossChart.data.datasets[0].data.shift();
                }
                lossChart.update();
            }
            
            if (data.throughput !== undefined) {
                throughputChart.data.labels.push(throughputChart.data.labels.length);
                throughputChart.data.datasets[0].data.push(data.throughput);
                if (throughputChart.data.labels.length > 100) {
                    throughputChart.data.labels.shift();
                    throughputChart.data.datasets[0].data.shift();
                }
                throughputChart.update();
            }
        }
        
        setInterval(async () => {
            try {
                const response = await fetch('/api/metrics');
                const data = await response.json();
                updateMetrics(data);
                updateCharts(data);
            } catch (e) {
                console.error('Failed to fetch metrics:', e);
            }
        }, 1000);
    </script>
</body>
</html>
"""


class MetricsDashboard:
    """
    Web dashboard for real-time training metrics.
    
    Features:
    - Real-time metric updates
    - Loss and throughput charts
    - GPU utilization display
    - RESTful API for metrics
    """
    
    def __init__(
        self,
        port: int = 8080,
        metrics_collector = None,
    ):
        """
        Initialize metrics dashboard.
        
        Args:
            port: Port for web server
            metrics_collector: MetricsCollector instance
        """
        if not FLASK_AVAILABLE:
            raise ImportError(
                "Flask not available. Install with: pip install flask flask-cors"
            )
        
        self.port = port
        self.metrics_collector = metrics_collector
        self.app = Flask(__name__)
        CORS(self.app)
        self._setup_routes()
        self._server_thread: Optional[threading.Thread] = None
        self._running = False
    
    def _setup_routes(self) -> None:
        """Setup Flask routes."""
        
        @self.app.route("/")
        def index():
            return render_template_string(DASHBOARD_HTML)
        
        @self.app.route("/api/metrics")
        def get_metrics():
            if self.metrics_collector:
                metrics = self.metrics_collector.get_metrics()
                # Extract latest values
                latest = {}
                for key, stats in metrics.items():
                    if isinstance(stats, dict) and "latest" in stats:
                        latest[key] = stats["latest"]
                    elif isinstance(stats, (int, float)):
                        latest[key] = stats
                return jsonify(latest)
            return jsonify({})
    
    def start(self) -> None:
        """Start the dashboard server."""
        if self._running:
            logger.warning("Dashboard already running")
            return
        
        self._running = True
        self._server_thread = threading.Thread(
            target=self._run_server,
            daemon=True,
        )
        self._server_thread.start()
        logger.info(f"Metrics dashboard started on http://localhost:{self.port}")
    
    def stop(self) -> None:
        """Stop the dashboard server."""
        self._running = False
        # Flask doesn't have a clean way to stop, so we just mark as stopped
        logger.info("Metrics dashboard stopped")
    
    def _run_server(self) -> None:
        """Run Flask server (in thread)."""
        self.app.run(host="0.0.0.0", port=self.port, debug=False, use_reloader=False)
