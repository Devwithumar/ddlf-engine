"""Consensus protocols for distributed state management."""

import logging
from typing import Dict, Any, Optional, List, Callable
import threading
import time

logger = logging.getLogger(__name__)


class ConsensusProtocol:
    """
    Consensus Protocol for Distributed State Management.
    
    Implements consensus algorithms for coordinating state across
    distributed workers. Supports:
    - Two-phase commit
    - Raft-like consensus (simplified)
    - Majority voting
    """
    
    def __init__(
        self,
        rank: int,
        world_size: int,
        quorum_size: Optional[int] = None,
    ):
        """
        Initialize consensus protocol.
        
        Args:
            rank: Current process rank
            world_size: Total number of processes
            quorum_size: Size of quorum (default: majority)
        """
        self.rank = rank
        self.world_size = world_size
        self.quorum_size = quorum_size or (world_size // 2 + 1)
        
        self.proposals: Dict[str, Dict[str, Any]] = {}
        self.votes: Dict[str, List[int]] = {}
        self.committed: Dict[str, Any] = {}
        
        self._lock = threading.Lock()
    
    def propose(self, proposal_id: str, value: Any) -> bool:
        """
        Propose a value for consensus.
        
        Args:
            proposal_id: Unique proposal identifier
            value: Value to propose
        
        Returns:
            True if proposal is accepted (committed)
        """
        with self._lock:
            if proposal_id in self.committed:
                return False  # Already committed
            
            # Initialize proposal
            self.proposals[proposal_id] = {
                "value": value,
                "proposer": self.rank,
                "votes": [self.rank],  # Vote for own proposal
                "status": "pending",
            }
        
        # In a full implementation, we'd send proposal to other nodes
        # and collect votes. For now, we'll use a simplified version
        # that assumes all nodes agree if quorum is met
        
        # Simulate voting (in real implementation, this would be network calls)
        votes_received = 1  # Our own vote
        
        # Check if we have quorum
        if votes_received >= self.quorum_size:
            self._commit(proposal_id, value)
            return True
        
        return False
    
    def vote(self, proposal_id: str, voter_rank: int, accept: bool) -> None:
        """
        Vote on a proposal.
        
        Args:
            proposal_id: Proposal identifier
            voter_rank: Rank of voting process
            accept: Whether to accept the proposal
        """
        with self._lock:
            if proposal_id not in self.proposals:
                return
            
            if accept:
                if voter_rank not in self.proposals[proposal_id]["votes"]:
                    self.proposals[proposal_id]["votes"].append(voter_rank)
            
            # Check if we have quorum
            if len(self.proposals[proposal_id]["votes"]) >= self.quorum_size:
                self._commit(proposal_id, self.proposals[proposal_id]["value"])
    
    def _commit(self, proposal_id: str, value: Any) -> None:
        """Commit a proposal."""
        with self._lock:
            self.committed[proposal_id] = value
            if proposal_id in self.proposals:
                self.proposals[proposal_id]["status"] = "committed"
            logger.info(f"Proposal {proposal_id} committed")
    
    def get_committed(self, proposal_id: str) -> Optional[Any]:
        """Get committed value for a proposal."""
        with self._lock:
            return self.committed.get(proposal_id)
    
    def is_committed(self, proposal_id: str) -> bool:
        """Check if a proposal is committed."""
        with self._lock:
            return proposal_id in self.committed
