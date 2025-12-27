'use client';

import { useState, useCallback, useEffect, useRef } from 'react';
import { GameState, BuildingType, Tool, TOOL_INFO } from '@/types/game';

interface AgentAction {
  x: number;
  y: number;
  building_type: number;
}

const BUILDING_TYPE_MAP: BuildingType[] = [
  'empty',          // 0 - bulldoze/clear
  'road',           // 1 - infrastructure
  'house_small',    // 2 - residential zone (spawns houses)
  'shop_small',     // 3 - commercial zone (spawns shops)
  'factory_small',  // 4 - industrial zone (spawns factories)
  'park',           // 5 - small park
  'police_station', // 6 - safety service
  'fire_station',   // 7 - fire protection
  'hospital',       // 8 - healthcare
  'school',         // 9 - education
  'power_plant',    // 10 - electricity
  'water_tower',    // 11 - water supply
  'tree',           // 12 - environment
  'rail',           // 13 - rail network
  'park_large',     // 14 - large park (3x3)
];

export function useAgentMode() {
  const [isAgentMode, setIsAgentMode] = useState(false);
  const [isAgentConnected, setIsAgentConnected] = useState(false);
  const [agentStatus, setAgentStatus] = useState<string>('Disconnected');
  const [actionDelay, setActionDelay] = useState(500); // ms between actions
  const intervalRef = useRef<NodeJS.Timeout | null>(null);

  // Check if agent server is available
  const checkAgentConnection = useCallback(async () => {
    try {
      const response = await fetch('/api/agent', {
        method: 'GET',
      });
      const data = await response.json();

      if (data.status === 'ok' && data.model_loaded) {
        setIsAgentConnected(true);
        setAgentStatus(`Connected: ${data.model_type || 'Unknown'}`);
        return true;
      } else {
        setIsAgentConnected(false);
        setAgentStatus('Agent server not ready');
        return false;
      }
    } catch (error) {
      setIsAgentConnected(false);
      setAgentStatus('Agent server not running');
      return false;
    }
  }, []);

  // Get action from agent
  const getAgentAction = useCallback(async (state: GameState): Promise<AgentAction | null> => {
    try {
      // Convert grid to simple integer array
      const gridData = state.grid.map(row =>
        row.map(tile => {
          const type = tile.building.type;
          if (type === 'road') return 1;
          if (type === 'house_small' || type === 'house_medium' || type === 'mansion' ||
              type === 'apartment_low' || type === 'apartment_high') return 2;
          if (type === 'shop_small' || type === 'shop_medium' || type === 'office_low' ||
              type === 'office_high' || type === 'mall') return 3;
          if (type === 'factory_small' || type === 'factory_medium' || type === 'factory_large' ||
              type === 'warehouse') return 4;
          if (type === 'park' || type === 'park_large') return 5;
          if (type === 'police_station') return 6;
          if (type === 'fire_station') return 7;
          if (type === 'hospital') return 8;
          if (type === 'school') return 9;
          return 0;
        })
      );

      const response = await fetch('/api/agent', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          grid: gridData,
          population: state.stats.population,
          budget: state.stats.money,
        }),
      });

      if (!response.ok) {
        console.error('Agent API error:', response.statusText);
        return null;
      }

      const data = await response.json();
      return data.action_details;
    } catch (error) {
      console.error('Failed to get agent action:', error);
      return null;
    }
  }, []);

  // Execute agent action
  const executeAgentAction = useCallback((
    action: AgentAction,
    state: GameState,
    placeAtTile: (x: number, y: number) => void,
    setTool: (tool: Tool) => void
  ) => {
    const buildingType = BUILDING_TYPE_MAP[action.building_type] || 'empty';

    // Find the corresponding tool for this building type
    let tool: Tool = 'select';

    if (buildingType === 'empty') {
      tool = 'bulldoze';
    } else if (buildingType === 'road') {
      tool = 'road';
    } else if (buildingType === 'house_small') {
      tool = 'zone_residential';
    } else if (buildingType === 'shop_small') {
      tool = 'zone_commercial';
    } else if (buildingType === 'factory_small') {
      tool = 'zone_industrial';
    } else {
      // Direct building placement
      const toolEntry = Object.entries(TOOL_INFO).find(
        ([_, info]) => _ === buildingType
      );
      if (toolEntry) {
        tool = toolEntry[0] as Tool;
      }
    }

    // Set the tool and place at tile
    setTool(tool);

    // Execute placement after a small delay to ensure tool is set
    setTimeout(() => {
      placeAtTile(action.x, action.y);
    }, 50);
  }, []);

  // Start agent mode
  const startAgentMode = useCallback(async (
    getState: () => GameState,
    placeAtTile: (x: number, y: number) => void,
    setTool: (tool: Tool) => void
  ) => {
    const connected = await checkAgentConnection();
    if (!connected) {
      setAgentStatus('Failed to connect. Start agent server first.');
      return false;
    }

    setIsAgentMode(true);
    setAgentStatus('Agent playing...');

    // Start action loop
    intervalRef.current = setInterval(async () => {
      const state = getState();

      // Stop if game is paused
      if (state.speed === 0) {
        return;
      }

      const action = await getAgentAction(state);
      if (action) {
        executeAgentAction(action, state, placeAtTile, setTool);
      }
    }, actionDelay);

    return true;
  }, [actionDelay, checkAgentConnection, getAgentAction, executeAgentAction]);

  // Stop agent mode
  const stopAgentMode = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    setIsAgentMode(false);
    setAgentStatus(isAgentConnected ? `Connected: ${agentStatus.split(':')[1] || ''}` : 'Disconnected');
  }, [isAgentConnected, agentStatus]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, []);

  return {
    isAgentMode,
    isAgentConnected,
    agentStatus,
    actionDelay,
    setActionDelay,
    checkAgentConnection,
    startAgentMode,
    stopAgentMode,
  };
}
