/**
 * The types of settings, which the old pages do not give. Taken from how plato/ reads
 * them and how configs/ writes them. Only the server page is done, as the example for
 * the others; there, only boolean and number are known, from the default value.
 */
export const settingTypes: Record<string, Record<string, string>> = {
  'configurations/server': {
    type: 'string',
    address: 'string',
    port: 'integer',
    disable_clients: 'boolean',
    device_wait_timeout: 'number of seconds',
    s3_endpoint_url: 'string',
    s3_bucket: 'string',
    random_seed: 'integer',
    ping_interval: 'number of seconds',
    ping_timeout: 'number of seconds',
    synchronous: 'boolean',
    detector_type: 'string',
    max_buffered_bytes: 'integer',
    max_payload_bytes: 'integer',
    periodic_interval: 'integer',
    simulate_wall_time: 'boolean',
    staleness_bound: 'integer',
    minimum_clients_aggregated: 'integer',
    minimum_edges_aggregated: 'integer',
    model_path: 'string',
    checkpoint_path: 'string',
    diloco: 'table',
    outbound_processors: 'list of strings',
    inbound_processors: 'list of strings',
    quantization_level: 'integer',
    downlink_bandwidth: 'number (Mbps)',
    uplink_bandwidth: 'number (Mbps)',
    edge_downlink_bandwidth: 'number (Mbps)',
    edge_uplink_bandwidth: 'number (Mbps)',
    network_to_sync: 'string',
    payload_timeout: 'number of seconds',
  },
};
