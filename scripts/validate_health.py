#!/usr/bin/env python3
"""Test script to validate health endpoints implementation."""
import json
import sys
import time

def test_health():
    """Test health endpoint."""
    print("=" * 60)
    print("Testing /health endpoint")
    print("=" * 60)
    
    from health.service import get_health_service
    hs = get_health_service()
    
    start = time.time()
    result = hs.check_health()
    elapsed = (time.time() - start) * 1000
    
    print(f"[PASS] Health check completed in {elapsed:.2f}ms")
    print(f"[PASS] Status: {result['status']}")
    print(f"[PASS] Version: {result['version']}")
    print(f"[PASS] FAISS loaded: {result['services']['faiss']['index_loaded']}")
    print(f"[PASS] Embeddings status: {result['services']['embeddings']['status']}")
    
    assert elapsed < 10, f"Health check took {elapsed:.2f}ms, expected <10ms"
    assert result['status'] in ['healthy', 'unhealthy']
    assert 'timestamp' in result
    assert 'services' in result
    
    print("\n[PASS] /health endpoint validation PASSED\n")


def test_detailed_health():
    """Test detailed health endpoint."""
    print("=" * 60)
    print("Testing /health/detailed endpoint")
    print("=" * 60)
    
    from health.service import get_health_service
    hs = get_health_service()
    
    result = hs.check_detailed_health()
    
    print(f"[PASS] Status: {result['status']}")
    print(f"[PASS] Services checked: {list(result['services'].keys())}")
    
    # Check FAISS
    if 'faiss' in result['services']:
        faiss = result['services']['faiss']
        print(f"  - FAISS: {faiss.get('status')} (vectors: {faiss.get('vectors', 0)})")
    
    # Check embeddings
    if 'embeddings' in result['services']:
        emb = result['services']['embeddings']
        print(f"  - Embeddings: {emb.get('status')} (model: {emb.get('model')})")
    
    # Check LLM providers
    if 'llm' in result['services']:
        llm = result['services']['llm']
        print(f"  - LLM: {llm.get('status')}")
        print(f"  - Priority: {llm.get('priority', [])}")
        print(f"  - Active provider: {llm.get('active_provider')}")
        for provider, info in llm.get('providers', {}).items():
            print(f"    - {provider}: configured={info.get('configured')}, healthy={info.get('healthy')}")
    
    assert 'status' in result
    assert 'timestamp' in result
    assert 'services' in result
    
    print("\n[PASS] /health/detailed endpoint validation PASSED\n")


def test_metrics():
    """Test metrics endpoint."""
    print("=" * 60)
    print("Testing /metrics endpoint")
    print("=" * 60)
    
    from health.service import get_health_service
    hs = get_health_service()
    
    result = hs.get_metrics()
    
    print(f"[PASS] Timestamp: {result['timestamp']}")
    print(f"[PASS] Application uptime: {result['application'].get('uptime_seconds', 0):.2f}s")
    print(f"[PASS] Knowledge base chunks: {result['knowledge_base'].get('indexed_chunks', 0)}")
    print(f"[PASS] LLM providers: {result['llm'].get('configured_providers', [])}")
    print(f"[PASS] Pipeline requests: {result['pipeline'].get('total_requests_handled', 0)}")
    
    assert 'timestamp' in result
    assert 'application' in result
    assert 'knowledge_base' in result
    assert 'llm' in result
    assert 'pipeline' in result
    assert 'performance' in result
    
    print("\n[PASS] /metrics endpoint validation PASSED\n")


def test_providers():
    """Test providers endpoint."""
    print("=" * 60)
    print("Testing /providers endpoint")
    print("=" * 60)
    
    from health.service import get_health_service
    hs = get_health_service()
    
    result = hs.get_providers_status()
    
    print(f"[PASS] Priority: {result['priority']}")
    print(f"[PASS] Active provider: {result['active_provider']}")
    print(f"[PASS] Providers:")
    for name, info in result['providers'].items():
        print(f"  - {name}: configured={info.get('configured')}, healthy={info.get('healthy')}, model={info.get('model')}")
    
    assert 'priority' in result
    assert 'active_provider' in result
    assert 'providers' in result
    assert isinstance(result['providers'], dict)
    
    print("\n[PASS] /providers endpoint validation PASSED\n")


def test_api_routes():
    """Test that API routes are properly configured."""
    print("=" * 60)
    print("Testing API routes")
    print("=" * 60)
    
    from api.main import app
    
    routes = {route.path: route.methods for route in app.routes}
    
    expected_routes = {
        '/health': {'GET'},
        '/health/detailed': {'GET'},
        '/metrics': {'GET'},
        '/providers': {'GET'},
        '/query': {'POST'},
    }
    
    for path, methods in expected_routes.items():
        assert path in routes, f"Route {path} not found"
        assert methods.issubset(routes[path]), f"Methods {methods} not in {routes[path]}"
        print(f"[PASS] {path}: {methods}")
    
    print("\n[PASS] API routes validation PASSED\n")


if __name__ == '__main__':
    try:
        test_health()
        test_detailed_health()
        test_metrics()
        test_providers()
        test_api_routes()
        
        print("=" * 60)
        print("ALL VALIDATION TESTS PASSED")
        print("=" * 60)
        sys.exit(0)
    except AssertionError as e:
        print(f"\n[FAIL] VALIDATION FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[FAIL] ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)