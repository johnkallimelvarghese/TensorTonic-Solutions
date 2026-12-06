import numpy as np

def bank_conflict_analysis(byte_addresses: np.ndarray, num_banks: int = 32, bank_width_bytes: int = 4) -> dict:
    """
    Returns a dict of int64 arrays: bank_ids and conflict_degree.
    """
    #Map every address to its bank
    bank_ids=((byte_addresses//bank_width_bytes)%num_banks).astype(np.int64,copy=False)

    #initialize conflicting degreedse
    conflicting_degree=np.zeros(
        byte_addresses.shape,
        dtype=np.int64
    )

    
    #process unique banks
    for bank in np.unique(bank_ids):

        # Find lanes accessing these banks
        lanes=np.where(bank_ids==bank)[0]
        #get addresses of those lanes
        bank_addresses=byte_addresses[lanes]

        # Count distinct addresses
        degree=np.unique(bank_addresses).size

        conflicting_degree[lanes]=degree

    
    return{
        "bank_ids":bank_ids,
        "conflict_degree":conflicting_degree
        
    }
    
        
